"""Engine：持有模型、KV cache、page table、sampler 和 graph runner。

职责边界
========

- Scheduler 负责"这一步要算哪些请求"（构造 Batch、填 input_ids/positions/out_loc）；
- Engine 负责"把 Batch 真的算出来"（forward + complete_one + 采样）。

M6 的 Engine 可以：

- 由 `Engine.from_config()` 自己读 HF config、meta 建模型、加载权重；
- 按剩余显存计算 KV 页数；
- 配置 page table / dummy page；
- 可选地使用 GraphRunner（当前 torch_ref 后端不支持捕获，会自动关闭）。

资源布局
========

page_table 的行/列在启动时固定，但内容由 CacheManager 按需填写：

    page_table[row, i] = 第 i 个 token 的 K/V 线性位置

KV 池额外多分配 1 页给 dummy 请求。
# 用于填充batch，token全部指向多分配的一页
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import torch

from minisgl.attention import TorchRefBackend
from minisgl.core import (
    Batch,
    Context,
    Req,
    SamplingParams,
    reset_global_ctx,
    set_global_ctx,
)
from minisgl.kvcache import MHAKVCache

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory
from .sample import BatchSamplingArgs, Sampler

if TYPE_CHECKING:
    from minisgl.models.config import ModelConfig
    from minisgl.models.qwen3 import Qwen3ForCausalLM


class ForwardOutput(NamedTuple):
    """一次 forward + sampling 的输出。

    - next_tokens_gpu：留在 GPU 上，下一步可以直接用；
    - next_tokens_cpu：拷回 CPU，调度器用它更新请求状态。

    原仓库还有一个 copy_done_event（overlap scheduling 用），
    M8 做重叠调度时再加。
    """

    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor


def _free_memory(device: torch.device) -> int:
    """同步 + 清缓存后，当前还能用的显存字节数。"""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return get_free_memory(device)


def _estimate_num_pages(
    config: EngineConfig,
    free_before: int,
    free_after: int,
) -> int:
    """按显存预算计算 KV 池页数。

    available = memory_ratio * 加载模型前的空闲显存 - 模型本身占用
    num_pages = available // 每页 KV 大小
    """
    model_config = config.model_config
    cache_per_page = (
        2  # K + V
        * model_config.head_dim
        * model_config.num_kv_heads
        * config.page_size
        * config.dtype.itemsize
        * model_config.num_layers
    )
    model_memory = max(0, free_before - free_after)
    available = int(config.memory_ratio * free_before) - model_memory
    # 全部可用显存比例按全部算
    num_pages = available // cache_per_page

    assert num_pages > 1, (
        "显存不够放下 KV cache："
        f"available={available}, cache_per_page={cache_per_page}"
    )
    return num_pages


class Engine:
    """单卡、单进程的最小推理引擎。"""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        config: ModelConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        page_size: int = 1,
        max_running_req: int = 4,
        max_seq_len: int = 64,
        num_pages: int | None = None,
        cuda_graph_bs: list[int] | None = None,
        cuda_graph_max_bs: int | None = 0,
    ) -> None:
        # torch.device("cuda") 没有 index；CUDA API 需要 cuda:0
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
#       获取显卡信息

        # 一个进程只有一个全局 Context；测试里创建多个 Engine 前先清空。
        reset_global_ctx()

        assert page_size >= 1
        assert max_running_req >= 1
        assert max_seq_len >= 1

        self.model = model
        self.device = device
        self.dtype = dtype
        self.page_size = page_size
        self.max_running_req = max_running_req
        self.max_seq_len = max_seq_len

        # 每个请求最多需要多少页（只是容量估算，不代表预先分配）。
        pages_per_req = math.ceil(max_seq_len / page_size)
        default_pages = max_running_req * pages_per_req
        self.num_pages = (
            default_pages if num_pages is None else num_pages
        )#没写就用估算的最大需要页数

        assert self.num_pages >= 1

        # 多留 1 页给 dummy（M6 的 CUDA graph 需要一个永远有效的地址）。
        pool_pages = self.num_pages + 1 #pool中最大可能数量

        # page_table 的列数要按页对齐：allocate_paged 会写到页边界，
        # 如果 max_seq_len 不是 page_size 的倍数会越界。
        aligned_seq_len = pages_per_req * page_size
        # token长度，按页对齐

        ctx = Context(page_size=page_size)
        ctx.kv_cache = MHAKVCache(
            num_kv_heads=config.num_kv_heads,
            num_layers=config.num_layers,
            head_dim=config.head_dim,
            num_pages=pool_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
        )
        ctx.attn_backend = TorchRefBackend()

        # M5 起 page_table 不再预填：由 CacheManager 按需分配页并写入。
        page_table = torch.zeros(
            (max_running_req + 1, aligned_seq_len),
            dtype=torch.int32,
            device=device,
        )#表矩阵-- page_table大小不变，只想显存动态确定，可复用之前kv

        # dummy 行全部指向池子最后一个位置（dummy 页的最后一个槽位）。
        page_table[max_running_req].fill_(pool_pages * page_size - 1)
        ctx.page_table = page_table#最后一页填无效值留空

        set_global_ctx(ctx)

        self.ctx = ctx
        self.page_table = page_table
        self.sampler = Sampler(device=device, vocab_size=config.vocab_size)
        #请求上下文状态/分页显存/采样器

        # dummy 请求：CUDA graph 补齐 batch 时用；M6 先建好，图关闭时不会跑。
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.long),
            table_idx=max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=SamplingParams(),
        )

        graph_stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda"
            else None
        )
        free_memory = (
            get_free_memory(device) if device.type == "cuda" else 0
        )
        self.graph_runner = GraphRunner(
            stream=graph_stream,
            device=device,
            model=model,
            attn_backend=ctx.attn_backend,
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
            max_seq_len=aligned_seq_len,
            vocab_size=config.vocab_size,
            dummy_req=self.dummy_req,
            dtype=dtype,
        )
        # 图

    @classmethod
    def from_config(cls, config: EngineConfig) -> "Engine":
        """按 EngineConfig 完成：建模型 -> 加载权重 -> 算页数 -> 建 Engine。"""
        from minisgl.layers import set_rope_device
        from minisgl.models import create_model, load_weight

        device = config.device
        if device.type == "cuda":
            if device.index is None:
                device = torch.device(
                    "cuda", torch.cuda.current_device()
                )
            torch.cuda.set_device(device)
        torch.manual_seed(42)#设定全局seed

        # RoPE 缓存在 meta 设备下无法创建，必须先指定真实设备
        set_rope_device(device)#必须建出两处空间
        

        free_before = (
            _free_memory(device) if device.type == "cuda" else 0
        )#清理后

        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(config.dtype)#统一格式
        try:
            # meta 设备只建形状，不真正分配显存---只建骨架
            with torch.device("meta"):
                model = create_model(config.model_config)
        finally:
            torch.set_default_dtype(old_dtype)#恢复默认

        model.load_state_dict(
            dict(load_weight(config.model_path, device))
        )

        free_after = (
            _free_memory(device) if device.type == "cuda" else 0
        )
        num_pages = (
            config.num_pages
            if config.num_pages is not None
            else _estimate_num_pages(config, free_before, free_after)
        )

        max_seq_len = (
            config.max_seq_len
            if config.max_seq_len is not None
            else config.max_position
        )
        max_seq_len = min(max_seq_len, num_pages * config.page_size)
        assert max_seq_len >= 1, "KV cache 太小，放不下一个 token"

        engine = cls(
            model,
            config.model_config,
            device=device,
            dtype=config.dtype,
            page_size=config.page_size,
            max_running_req=config.max_running_req,
            max_seq_len=max_seq_len,
            num_pages=num_pages,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
        )
        engine.engine_config = config
        return engine

    def forward_batch(
        self,
        batch: Batch,
        args: BatchSamplingArgs,
    ) -> ForwardOutput:
        """计算一个 batch，采样出每条请求的下一个 token。

        调用前提（由 Scheduler.prepare_batch 保证）：

        - batch.input_ids / positions / out_loc 已经填好；
        - batch.attn_metadata 已经由 attention backend 准备好。
        """
        # forward 期间把 batch 挂到全局 Context 上，
        # AttentionLayer 在模型深处通过 get_global_ctx().batch 取它。
        with self.ctx.forward_batch(batch):#判断是否batch 
            if self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model()  # [bs, vocab]//前向---model是前向
                # 把batch信息挂载到ctx上之后，交给.model内部去调用

        # 推进每条请求的长度：
        #   cached_len = 旧 device_len
        #   device_len += 1
        # 这里只是"预留"下一个 token 的位置，token 本身由 Scheduler
        # 拿到采样结果后 append_host 追加。
        for req in batch.reqs:
            req.complete_one()  #完成，前进一步

        next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(
            torch.int32
        )#改变token序号格式---返回token选择的下标
        next_tokens_cpu = next_tokens_gpu.cpu()
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu)


__all__ = ["Engine", "ForwardOutput"]
