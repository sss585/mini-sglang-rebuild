"""KV cache：分页存储（M2）、前缀复用（M5）。"""

from __future__ import annotations

import torch

from minisgl.kvcache.base import (
    BaseCacheHandle,
    BaseKVCachePool,
    BasePrefixCache,
    InsertResult,
    MatchResult,
    SizeInfo,
)
from minisgl.kvcache.mha_pool import MHAKVCache
from minisgl.kvcache.naive_cache import NaiveCacheHandle, NaivePrefixCache
from minisgl.kvcache.radix_cache import (
    RadixCacheHandle,
    RadixPrefixCache,
    RadixTreeNode,
)


def create_prefix_cache(
    device: torch.device,
    cache_type: str,
    page_size: int,
) -> BasePrefixCache:
    """按名字创建前缀缓存（M5）。"""
    if cache_type == "radix":
        return RadixPrefixCache(device, page_size)
    if cache_type == "naive":
        return NaivePrefixCache(device, page_size)
    raise ValueError(f"Unknown prefix cache type: {cache_type}")


__all__ = [
    "BaseKVCachePool",
    "BaseCacheHandle",
    "BasePrefixCache",
    "SizeInfo",
    "InsertResult",
    "MatchResult",
    "MHAKVCache",
    "NaivePrefixCache",
    "NaiveCacheHandle",
    "RadixPrefixCache",
    "RadixCacheHandle",
    "RadixTreeNode",
    "create_prefix_cache",
]
