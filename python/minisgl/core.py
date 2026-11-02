#00.33.0 
"""全局运行上下文与请求/批次状态。

上下文请求与批处理状态的定义

Context 保存一次推理运行中"到处都要用"的对象：

- page_size：一页装多少个 token；
- page_table：每个请求的 token 对应 KV 池里的哪些线性位置；
- kv_cache：K/V 分页池；
- attn_backend：attention 的实现（M2 是 PyTorch 参考版）。

Req / Batch 描述"这一步要算什么"：

- Req：一条请求的序列长度、已缓存长度、本步新增长度；
- Batch：本步参与计算的一组请求 + 扁平化后的 input_ids / positions / out_loc。

M3 在 M2 的基础上补齐：

- `SamplingParams`：一条请求的采样参数；
- `Req.sampling_params`：采样时按请求取参数；
- `Req.cache_handle`：前缀缓存句柄，M3 先留 None，M5 接 Radix cache；
- `Batch.padded_reqs`：CUDA graph 用的补齐请求列表，M3 先等于 reqs。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generator, Literal

import torch

if TYPE_CHECKING:#运行时是flase的常量
    # 只用于类型标注，运行时不需要导入，避免循环依赖。
    from minisgl.attention.base import BaseAttnBackend, BaseAttnMetadata
    from minisgl.kvcache.base import BaseCacheHandle, BaseKVCachePool


@dataclass
class SamplingParams:
    """一条请求的采样参数。

    这些参数决定“拿到 logits 之后怎么选下一个 token”：

    - temperature：温度。0（或 top_k=1）表示 greedy；
      越大分布越平，越小越接近 argmax。
    - top_k：只在前 k 个候选里采样；-1 表示不限制。
    - top_p：核采样（nucleus）。只保留累计概率达到 top_p 的最小集合；
      1.0 表示不限制。
    - ignore_eos：忽略结束符，强行生成到 max_tokens。
    - max_tokens：最多生成多少个 token（用户请求的预算）。

    注意：temperature 和 top_k 只是决定“怎么采样”，
    真正生成多少 token 还受 max_tokens 和 EOS 影响。
    """

    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024

    @property
    def is_greedy(self) -> bool:
        """是否走 argmax 快路径。

        两种情况等价于 greedy：

        - temperature <= 0：逻辑上就是直接取最大概率；
        - top_k == 1：候选只剩一个，采样结果也是 argmax。

        但 top_p < 1 时不能算 greedy：它还要先截断分布。
        """
        return (self.temperature <= 0.0 or self.top_k == 1) and self.top_p == 1.0


@dataclass(eq=False)
class Req:
    """一条请求的最小状态。
    true会让其注重内容，a=b逐字符比较-不可哈希，  ----纯数据变量
    false之后作为对象，用变量序号比较，可hash     ----可变对象变量
    eq=False：用对象身份比较/哈希，方便放进 set（M3/M4 的调度器会用）。
    """

    # 当前完整序列（prompt + 已生成的 token），放在 CPU 上。
    input_ids: torch.Tensor
    # page_table 的行号：这个请求的 token 位置从 page_table[table_idx] 读。
    table_idx: int
    # 已经算过、K/V 已在池里的 token 数。
    cached_len: int
    # 最多还能生成多少 token。
    output_len: int = 1#语义上强行截断
    uid: int = 0

    # 采样参数：同一 batch 里每条请求可以不同
    # （例如一条 greedy、一条 temperature=0.8）。
    sampling_params: SamplingParams = field(default_factory=SamplingParams)

    # 前缀缓存的句柄。M3 还没有 Radix cache，先留 None；
    # M5 会用它记录“哪些 token 的前缀已经在池里、可以复用”。
    cache_handle: BaseCacheHandle | None = None

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu
        assert self.input_ids.dim() == 1

        # device_len：序列当前长度（也是下一步 positions 的上界）
        self.device_len = len(self.input_ids)#提示词长度
        # max_device_len：算上最多还能生成多少，序列最终能到多长
        self.max_device_len = self.device_len + self.output_len
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len

    @property
    def remain_len(self) -> int:
        """还能生成多少 token。"""
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        """本步要计算的 token 数。

        prefill：整段 prompt（cached_len=0）；
        decode：1（cached_len = device_len - 1）。
        """
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        """本步结束后推进状态：已算部分变成 device_len，序列再长 1。

        调用顺序：
        1. append_host(next_token) 把新 token 拼到 input_ids；
        2. complete_one() 更新 cached_len / device_len。
        """
        self.cached_len = self.device_len
        self.device_len += 1#本轮prefill结束，decode+1

    def append_host(self, next_token: torch.Tensor) -> None:
        """把新生成的 token 追加到 CPU 序列末尾。"""
        self.input_ids = torch.cat([self.input_ids, next_token])#拼接

    @property
    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:#print的内容，用于调试
        return (
            f"{type(self).__name__}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


@dataclass
class Batch:
    """本步参与计算的一组请求。

    这些扁平字段由调度器/模型加载器在 forward 之前填好：

    - input_ids：本步所有请求的新 token，形状 [T]；---指一维
    - positions：每个 token 的序列位置，形状 [T]，给 RoPE 用；
    - out_loc：每个 token 的 K/V 写入位置，形状 [T]；
    - attn_metadata：attention 后端在 prepare_metadata 里生成。
    """

    reqs: list[Req]
    phase: Literal["prefill", "decode"]

    input_ids: torch.Tensor = field(init=False)#不放入init内，不需要初始化
    positions: torch.Tensor = field(init=False)
    out_loc: torch.Tensor = field(init=False)
    attn_metadata: BaseAttnMetadata = field(init=False)

    # CUDA graph 要求 batch 大小固定，会把真实请求补齐成 padded_reqs。
    # M3 还没有 CUDA graph，先让它等于 reqs；M6 再真正补齐。
    padded_reqs: list[Req] = field(init=False)

    def __post_init__(self) -> None:
        self.padded_reqs = self.reqs

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    @property
    def size(self) -> int:
        return len(self.reqs)


@dataclass
class Context:
    """一次推理运行的环境。

    page_size 在构造时确定；其余字段由 Engine / 模型加载器
    在资源分配完成后填入，所以标成 init=False。
    """

    page_size: int

    # 形状：[max_running_req (+1 个 dummy), max_seq_len]  序列合集---[batch_size,max_len,single_token]
    # 存的是"线性位置"（page_id * page_size + slot），不是页号。
    page_table: torch.Tensor = field(init=False)

    # 每层的 K/V 池，M2 的实现是 kvcache.mha_pool.MHAKVCache。
    kv_cache: BaseKVCachePool = field(init=False)

    # attention 后端；M2 先接 PyTorch 参考实现，之后可换 FlashInfer。
    attn_backend: BaseAttnBackend = field(init=False)

    # 当前正在 forward 的 batch；由 forward_batch() 管理。   ---当前选择running的batch
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager#上下文管理器
    def forward_batch(self, batch: Batch) -> Generator[None, None, None]:
        """在 forward 期间把 batch 挂到 Context 上。

        模型深处的 AttentionLayer 不直接接收 batch 参数，
        而是通过 get_global_ctx().batch 拿到它。
        """
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch#上下文内暂时挂载起来
            yield
        finally:
            self._batch = None#用于控制状态---只传一个变量且自动变化---统一接口


# 一个进程里通常只有一个 Context。
# 模型层代码（AttentionLayer）通过 get_global_ctx() 访问它，
# 避免把 ctx 沿着每一层 forward 一路传下去。
_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context) -> None:
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX


def reset_global_ctx() -> None:
    """清除全局 Context。

    正常运行时不需要调用；测试里创建第二个 runner 时用它重置。
    """
    global _GLOBAL_CTX
    _GLOBAL_CTX = None
