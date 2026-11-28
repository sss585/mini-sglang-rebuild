"""权重加载：把 safetensors 里的 HF 参数名转成模型参数名。

这个文件在整条链路里的位置
==========================

    model.safetensors
       │  ← 这个文件负责：读文件 + 改名 + 融合
       ▼
    (参数名, 张量) 的生成器
       │  ← 调用方收集成 dict
       ▼
    BaseOP.load_state_dict(dict)   （layers/base.py）
       │  ← 负责：按名字把张量装进模型属性
       ▼
    模型对象

所以 load_weight 负责三步：

1. 从 safetensors 读出张量；
2. TP>1 时按原始 HF 名字切成本 rank 分片；
3. 把 HF 的名字改成模型用的名字，并融合 QKV / gate_up。

它**不负责**把张量装进模型对象（那是 load_state_dict 的事），
也**不负责** dtype 转换、tied embedding 处理（那是模型构造时的事）。

HF checkpoint 与本仓库模型的参数名大部分相同，只有两处需要合并：

- q_proj / k_proj / v_proj  ->  qkv_proj（按 q、k、v 顺序拼接）
- gate_proj / up_proj       ->  gate_up_proj（按 gate、up 顺序拼接）

具体例子：

    输入（HF 名字）                              形状
    model.layers.0.self_attn.q_proj.weight       (2048, 1024)
    model.layers.0.self_attn.k_proj.weight       (1024, 1024)
    model.layers.0.self_attn.v_proj.weight       (1024, 1024)
    model.layers.0.self_attn.o_proj.weight       (1024, 2048)

    输出（模型名字）
    model.layers.0.self_attn.qkv_proj.weight     (4096, 1024)
    model.layers.0.self_attn.o_proj.weight       (1024, 2048)

为什么融合：模型里用一个 Linear 一次算出 QKV（或 gate/up），
少一次 kernel 调用、少一份权重对象；对应 M1 的 LinearReplicated
和 M9 的并行实现。
"""

from __future__ import annotations
# ↑ 延迟求值类型注解，允许写 tuple[str, torch.Tensor] 这类语法。

import glob
# glob：按通配符找文件。一个模型可能被切成多个 .safetensors 分片。

from pathlib import Path
# Path：比字符串拼接更安全的路径操作，例如 Path(dir) / "*.safetensors"。

from typing import Iterator
# Iterator：标注这个函数是生成器，逐个产出 (name, tensor)。

import torch
from safetensors import safe_open
# safetensors：HF 的权重文件格式。
# safe_open 是"惰性打开"：打开文件时不会把全部内容读进内存，
# 调用 get_tensor(name) 时才真正加载那一个张量。

# ---------------------------------------------------------------------------
# 名字映射表
# ---------------------------------------------------------------------------
# 融合组：原始后缀 -> (融合后的后缀, 拼接顺序)
#
# 为什么 q/k/v 三项都映射到同一个 qkv_proj：
# 无论当前读到的是 q、k 还是 v，都需要知道：
#   - 最终名字是什么（qkv_proj.weight）
#   - 自己在这组里是哪个槽位（q / k / v）
#   - 这组一共要有哪些槽位（q, k, v）——用于判断是否凑齐
_MERGE_GROUPS = {
    ".q_proj": (".qkv_proj", ("q", "k", "v")),
    ".k_proj": (".qkv_proj", ("q", "k", "v")),
    ".v_proj": (".qkv_proj", ("q", "k", "v")),
    ".gate_proj": (".gate_up_proj", ("gate", "up")),
    ".up_proj": (".gate_up_proj", ("gate", "up")),
}

# 每个原始后缀在融合组里的槽位名。
# 单独拆出来，是为了让 _MERGE_GROUPS 的元组更短、更好读。
_SLOT_NAMES = {
    ".q_proj": "q",
    ".k_proj": "k",
    ".v_proj": "v",
    ".gate_proj": "gate",
    ".up_proj": "up",
}

# 多模态模型会把语言模型权重包在 language_model. 下，加载后要去掉这个前缀。
# 例如 language_model.model.layers.0... -> model.layers.0...
_STRIP_PREFIX = "language_model."
# 视觉塔和投影层不属于 LLM，直接跳过。
# startswith 可以接收元组，表示"任意一个前缀匹配即可"。
_SKIP_PREFIXES = ("vision_tower.", "multi_modal_projector.")


def _merge_info(name: str) -> tuple[str, str, tuple[str, ...]] | None:
    """判断一个参数名是否属于融合组。

    返回值是三元组：
    - 融合后的完整名字
    - 当前张量的槽位（q / k / v / gate / up）
    - 这个组需要的全部槽位

    例如：
        model.layers.0.self_attn.q_proj.weight
        -> ("model.layers.0.self_attn.qkv_proj.weight", "q", ("q", "k", "v"))

    不属于任何融合组则返回 None。
    """
    for suffix, (fused_suffix, slots) in _MERGE_GROUPS.items():
        # 用子串判断：".q_proj" 会命中 "...self_attn.q_proj.weight"
        if suffix in name:
            # replace 把后缀换掉，保留前面的层号/模块名
            return name.replace(suffix, fused_suffix), _SLOT_NAMES[suffix], slots
    return None


def _shard_weight(name, tensor, info, model_config):
    """按原始 HF 参数名切分，必须在 Q/K/V、gate/up 融合之前执行。

    weight=[out,in]：Q/K/V、gate/up 切输出轴 0；O/down 切输入轴 1。
    norm 与 row bias 复制。clone() 很重要：切片即使 contiguous 也可能
    引用完整权重的 storage；clone 才能真正释放非本 rank 的数据。
    """
    if info.tp_size == 1:
        return tensor
    rank, size = info.tp_rank, info.tp_size

    def split(dim):
        if tensor.size(dim) % size:
            raise ValueError(f"{name} 的维度 {dim} 不能被 tp_size={size} 整除")
        width = tensor.size(dim) // size
        return tensor.narrow(dim, rank * width, width).clone()

    if name in ("model.embed_tokens.weight", "lm_head.weight", "lm_head.bias"):
        # 词表补齐保证各 rank all-gather 输入形状相同。
        width = (tensor.size(0) + size - 1) // size
        start = rank * width
        rows = max(0, min(width, tensor.size(0) - start))
        local = tensor.new_zeros((width, *tensor.shape[1:]))
        if rows:
            local[:rows] = tensor[start:start + rows]
        return local
    if any(f".{p}." in name for p in ("k_proj", "v_proj")):
        if model_config is None:
            raise ValueError("TP 权重加载需要 model_config，才能按 GQA head 切分")
        _, local_kv = info.local_heads(model_config.num_qo_heads, model_config.num_kv_heads)
        if model_config.num_kv_heads < size:
            replicas = size // model_config.num_kv_heads
            head_id = rank // replicas
            width = local_kv * model_config.head_dim
            return tensor.narrow(0, head_id * width, width).clone()
        return split(0)
    if any(f".{p}." in name for p in ("q_proj", "gate_proj", "up_proj")):
        return split(0)
    if any(f".{p}.weight" in name for p in ("o_proj", "down_proj")):
        return split(1)
    return tensor


def load_weight(model_path: str, device: torch.device, *, model_config=None) -> Iterator[tuple[str, torch.Tensor]]:
    """流式加载权重，逐个 yield (参数名, 张量)。
    从文件提取tensor并返回，遇到融合张量缓存
    参数：
    - model_path：包含 *.safetensors 的目录（可以是单个文件或多个分片）；
    - device：张量直接加载到哪个设备。传 cuda 可以避免"先到 CPU 再拷到 GPU"。

    为什么用生成器而不是返回一个 dict：---有yield就是生成器函数，第一次调用自动只返回生成器，next再进一步执行
    - 调用方可以边读边处理，不必等整份权重都读完；
    - 生成器每次只让一个张量处于"已加载"状态，峰值内存低；
    - 在 8GB 卡上，少一次整模型拷贝很重要。

    M9：tp>1 按当前 DistributedInfo 切分权重，Q/K/V、gate/up 各自
    分片后再融合；需要传 model_config 判断 GQA 的 KV 复制布局。
    """
    from minisgl.distributed import get_distributed_info
    info = get_distributed_info()
    if info.tp_size > 1:
        if model_config is None:
            raise ValueError("tp>1 加载权重必须传入 model_config")
        info.local_heads(model_config.num_qo_heads, model_config.num_kv_heads)
    # 一个模型可能被切成多个文件（例如 model-00001-of-00004.safetensors）。
    # sorted 保证文件顺序稳定，输出顺序可复现。
    files = sorted(glob.glob(str(Path(model_path) / "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"{model_path} 下没有 *.safetensors 文件")

    # 融合缓冲：融合名 -> {槽位: 张量}
    #
    # 为什么放在文件循环外：
    # q/k/v 有可能被切到不同分片文件里，必须跨文件保留已读到的部分。
    #
    # 为什么用 dict 而不是列表：
    # 文件里的 key 顺序不保证是 q、k、v，用槽位名索引可以按任意顺序到达。
    merge_buf: dict[str, dict[str, torch.Tensor]] = {}

    for file in files:
        # safe_open 是惰性的：不会把整个文件读进内存，get_tensor 才真正加载。
        # framework="pt" 表示返回 PyTorch 张量；device 可以直接指定 cpu / cuda。
        with safe_open(file, framework="pt", device=str(device)) as f:
            for raw_name in f.keys():
                # 跳过视觉/多模态部分，只保留语言模型
                if raw_name.startswith(_SKIP_PREFIXES):
                    continue

                # 注意顺序：先用原始名字取张量，再改名字。
                # get_tensor 需要的是文件里的原始 key。
                tensor = f.get_tensor(raw_name)
                name = raw_name.removeprefix(_STRIP_PREFIX)
                tensor = _shard_weight(name, tensor, info, model_config)

                info_for_merge = _merge_info(name)
                if info_for_merge is None:
                    # 普通参数：名字不变，直接交给调用方。
                    # yield 会暂停在这里，等调用方取走后再继续。
                    yield name, tensor
                    continue

                # 融合参数：先放进缓冲，等这一组的槽位都到齐
                merged_name, slot, slots = info_for_merge
                merge_buf.setdefault(merged_name, {})[slot] = tensor

                # all(...)：例如 q、k、v 三个槽位是否都已出现
                if all(s in merge_buf[merged_name] for s in slots):
                    # 按 (q, k, v) 或 (gate, up) 的固定顺序取出
                    parts = [merge_buf[merged_name][s] for s in slots]

                    # 从缓冲里删掉，防止重复处理、也尽早释放引用。
                    # 注意：局部变量 parts 仍然引用着 q/k/v，
                    # 它们要等生成器下一次恢复执行时才可能被回收。
                    del merge_buf[merged_name]

                    # 所有 Linear 权重都是 [out_features, in_features]，
                    # 所以沿 dim=0（输出维度）拼接：
                    #   q (2048, 1024) + k (1024, 1024) + v (1024, 1024)
                    #   -> (4096, 1024)
                    yield merged_name, torch.cat(parts, dim=0)

    # 例如 checkpoint 缺了 v_proj：不应该静默加载出一个错误的模型。
    # 走到这里如果缓冲非空，说明某个融合组只凑到了一部分。
    assert not merge_buf, f"checkpoint 里有不完整的融合组: {list(merge_buf)}"
