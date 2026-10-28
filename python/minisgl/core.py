"""全局运行上下文与请求/批次状态。

Context 保存一次推理运行中"到处都要用"的对象：

- page_size：一页装多少个 token；
- page_table：每个请求的 token 对应 KV 池里的哪些线性位置；
- kv_cache：K/V 分页池；
- attn_backend：attention 的实现（M2 是 PyTorch 参考版）。

Req / Batch 描述"这一步要算什么"：

- Req：一条请求的序列长度、已缓存长度、本步新增长度；
- Batch：本步参与计算的一组请求 + 扁平化后的 input_ids / positions / out_loc。

M2 的 Req/Batch 只包含 attention 需要的字段。
M3 会继续加入 SamplingParams、cache_handle、padded_reqs 等，
并让调度器真正负责填这些字段。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generator, Literal

import torch

if TYPE_CHECKING:
    # 只用于类型标注，运行时不需要导入，避免循环依赖。
    from minisgl.attention.base import BaseAttnBackend, BaseAttnMetadata
    from minisgl.kvcache.base import BaseKVCachePool


@dataclass(eq=False)
class Req:
    """一条请求的最小状态。

    eq=False：用对象身份比较/哈希，方便放进 set（M3/M4 的调度器会用）。
    """

    # 当前完整序列（prompt + 已生成的 token），放在 CPU 上。
    input_ids: torch.Tensor
    # page_table 的行号：这个请求的 token 位置从 page_table[table_idx] 读。
    table_idx: int
    # 已经算过、K/V 已在池里的 token 数。
    cached_len: int
    # 最多还能生成多少 token。
    output_len: int = 1
    uid: int = 0

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu
        assert self.input_ids.dim() == 1

        # device_len：序列当前长度（也是下一步 positions 的上界）
        self.device_len = len(self.input_ids)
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
        self.device_len += 1

    def append_host(self, next_token: torch.Tensor) -> None:
        """把新生成的 token 追加到 CPU 序列末尾。"""
        self.input_ids = torch.cat([self.input_ids, next_token])

    @property
    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


@dataclass
class Batch:
    """本步参与计算的一组请求。

    这些扁平字段由调度器/模型加载器在 forward 之前填好：

    - input_ids：本步所有请求的新 token，形状 [T]；
    - positions：每个 token 的序列位置，形状 [T]，给 RoPE 用；
    - out_loc：每个 token 的 K/V 写入位置，形状 [T]；
    - attn_metadata：attention 后端在 prepare_metadata 里生成。
    """

    reqs: list[Req]
    phase: Literal["prefill", "decode"]

    input_ids: torch.Tensor = field(init=False)
    positions: torch.Tensor = field(init=False)
    out_loc: torch.Tensor = field(init=False)
    attn_metadata: BaseAttnMetadata = field(init=False)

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

    # 形状：[max_running_req (+1 个 dummy), max_seq_len]
    # 存的是"线性位置"（page_id * page_size + slot），不是页号。
    page_table: torch.Tensor = field(init=False)

    # 每层的 K/V 池，M2 的实现是 kvcache.mha_pool.MHAKVCache。
    kv_cache: BaseKVCachePool = field(init=False)

    # attention 后端；M2 先接 PyTorch 参考实现，之后可换 FlashInfer。
    attn_backend: BaseAttnBackend = field(init=False)

    # 当前正在 forward 的 batch；由 forward_batch() 管理。
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def forward_batch(self, batch: Batch) -> Generator[None, None, None]:
        """在 forward 期间把 batch 挂到 Context 上。

        模型深处的 AttentionLayer 不直接接收 batch 参数，
        而是通过 get_global_ctx().batch 拿到它。
        """
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch
            yield
        finally:
            self._batch = None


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
