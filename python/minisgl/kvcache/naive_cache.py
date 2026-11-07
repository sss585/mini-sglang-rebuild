"""Naive prefix cache：完全不复用前缀（M5 的对照组）。

它永远返回 cached_len=0，也从不往缓存里插东西。
用途：

- 作为“关掉前缀复用”的 baseline，验证 radix cache 不改变输出；
- 在小规模测试里避免淘汰逻辑的干扰。

实现上什么都不做，所以永远不会产生可淘汰的 token，
`evict(size>0)` 会直接报错。
"""

from __future__ import annotations

import torch

from .base import (
    BaseCacheHandle,
    BasePrefixCache,
    InsertResult,
    MatchResult,
    SizeInfo,
)


class NaiveCacheHandle(BaseCacheHandle):
    def __init__(self, device: torch.device) -> None:
        super().__init__(cached_len=0)
        self._empty = torch.empty(0, dtype=torch.int32, device=device)

    def get_matched_indices(self) -> torch.Tensor:
        return self._empty


class NaivePrefixCache(BasePrefixCache):
    def __init__(self, device: torch.device, page_size: int) -> None:
        super().__init__()
        self.device = device
        self.page_size = page_size
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)

    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        del handle, unlock

    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        del input_ids
        return MatchResult(NaiveCacheHandle(self.device))

    def insert_prefix(
        self,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
    ) -> InsertResult:
        del input_ids, indices
        return InsertResult(0, NaiveCacheHandle(self.device))

    def evict(self, size: int) -> torch.Tensor:
        if size == 0:
            return self.empty_tensor
        raise RuntimeError("NaivePrefixCache 不支持淘汰")

    def reset(self) -> None:
        pass

    @property
    def size_info(self) -> SizeInfo:
        return SizeInfo(evictable_size=0, protected_size=0)

    def check_integrity(self) -> None:
        pass


__all__ = ["NaivePrefixCache", "NaiveCacheHandle"]
