"""KV cache 的接口定义。

为什么需要 KV cache
==================

没有 cache 时，生成第 N 个 token 要把前 N-1 个 token 全部重新算一遍，
每步计算量 O(N)。有了 cache 后：

- prefill：算完整段 prompt，把每层的 K/V 写进池子；
- decode：只输入新 token（q_len=1），从池子读历史 K/V，计算量 O(1)。

池子的形状
==========

每个层都有 K 池和 V 池：

    [num_pages, page_size, num_kv_heads, head_dim]

把前两维展平就是"线性位置"：

    线性位置 = page_id * page_size + 页内偏移

mini-sglang 的 page table 里存的就是这种**线性位置**，不是页号。
这样做的好处是 attention 后端可以直接用 `indices` 去 gather，
不需要再经过一次"页号 -> 地址"的转换。

本文件只定义接口，不实现存储：
- M2 的实现是 `mha_pool.py`（分页池 + naive cache）；
- M5 会实现 `radix_cache.py`（前缀复用 + 淘汰）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

import torch


class BaseKVCachePool(ABC):
    """K/V 存储池的接口。

    继承 ABC 而不是像 BaseOP 那样只写 @abstractmethod：
    这里的子类必须实现所有方法，否则实例化时直接报错。
    """

    @abstractmethod
    def k_cache(self, index: int) -> torch.Tensor:
        """返回第 index 层的 K 池。

        形状：``[num_pages, page_size, num_kv_heads, head_dim]``。
        attention 通过 page table / out_loc 里的线性位置从里面取数据。
        """

    @abstractmethod
    def v_cache(self, index: int) -> torch.Tensor:
        """返回第 index 层的 V 池，形状同 k_cache。"""

    @abstractmethod
    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor,
        layer_id: int,
    ) -> None:
        """把本步新算出的 K/V 写进第 layer_id 层。

        参数形状：
        - k:      ``[num_tokens, num_kv_heads, head_dim]``
        - v:      ``[num_tokens, num_kv_heads, head_dim]``
        - out_loc:``[num_tokens]``，每个元素是池内的线性位置
                   （page_id * page_size + 页内偏移）

        典型用法：prefill 时写入整段 prompt 的 K/V；
        decode 时只写一个位置。
        """

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """池所在的设备（cpu / cuda）。"""

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype:
        """池的数据类型（bf16 / fp16 / fp32）。"""

    @property
    @abstractmethod
    def num_layers(self) -> int:
        """有多少层，每层各有一份 K/V。"""


@dataclass(frozen=True)
class BaseCacheHandle(ABC):
    """一次前缀匹配的结果句柄。

    为什么是 frozen dataclass：
    - 句柄会被多处共享（scheduler、cache manager），只读更安全；
    - 可以直接打印、比较，调试方便。

    cached_len 表示"命中前缀的长度"：
    - 0：没有命中，需要从第 0 个 token 开始算；
    - >0：前 cached_len 个 token 的 K/V 已经在池里，本次只需算后面的。
    """

    cached_len: int

    @abstractmethod
    def get_matched_indices(self) -> torch.Tensor:
        """返回命中前缀在池内的线性位置，形状 ``[cached_len]``。

        没有命中时返回空张量。
        """


class SizeInfo(NamedTuple):
    """缓存容量统计（M5 radix cache 使用）。

    - evictable_size：未被锁、可以被淘汰的 token 数；
    - protected_size：被引用/锁定、不能淘汰的 token 数。
    """

    evictable_size: int
    protected_size: int

    @property
    def total_size(self) -> int:
        return self.evictable_size + self.protected_size


class InsertResult(NamedTuple):
    """插入前缀后的结果（M5 使用）。

    - cached_len：插入前已经命中的长度，这部分旧引用应当被释放；
    - handle：插入后的句柄。---缓存插入树的时候可能已有部分插入了
    """

    cached_len: int
    handle: BaseCacheHandle


class MatchResult(NamedTuple):
    """前缀匹配结果（M5 使用）。

    cuda_handle 里的 indices 只有在 handle 被 lock 之后才安全使用，
    否则可能被其他请求淘汰。
    """

    cuda_handle: BaseCacheHandle


class BasePrefixCache(ABC):
    """前缀缓存接口（M5 实现 RadixCache）。

    M2 只需要 K/V 池本身；这里先把接口定下来，
    是为了让 M5 的 radix cache 能直接接到同一套主循环上。
    """

    @abstractmethod
    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        """锁定/解锁一个句柄。

        被锁定的前缀不能被 evict。注意这个方法只改变引用计数，
        不修改缓存内容。

        句柄必须在 match_prefix 返回后尽快锁定，否则在使用其
        indices 期间可能被别的请求淘汰。
        """

    @abstractmethod
    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        """查找 input_ids 的最长已缓存前缀。

        input_ids 形状 ``[seq_len]``。返回的 indices 只有在
        handle 被 lock 后才安全。
        """

    @abstractmethod
    def insert_prefix(
        self,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
    ) -> InsertResult:
        """把一段新前缀插入缓存。

        input_ids 和 indices 形状都是 ``[seq_len]``，一一对应。
        """

    @abstractmethod
    def evict(self, size: int) -> torch.Tensor:
        """淘汰至少 size 个 token，返回被淘汰的线性位置。

        - evict(0) 永远安全，什么都不做；
        - 实际淘汰的数量可能大于请求值；
        - 请求值超过可淘汰容量时抛 RuntimeError。
        """

    @abstractmethod
    def reset(self) -> None:
        """清空缓存，回到初始状态。"""

    @property
    @abstractmethod
    def size_info(self) -> SizeInfo:
        """返回当前缓存容量统计。"""

    @abstractmethod
    def check_integrity(self) -> None:
        """自检：缓存内部状态不一致时抛异常（调试用）。"""
