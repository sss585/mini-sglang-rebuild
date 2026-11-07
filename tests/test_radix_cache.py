"""M5: RadixPrefixCache 的单元测试（不需要 GPU）。

覆盖：
1. 插入 / 匹配 / 节点分裂；
2. 共享前缀后插入不同后缀；
3. lock / unlock 与 size_info；
4. LRU 淘汰、被锁节点不能淘汰；
5. page_size > 1 时按页对齐；
6. reset / check_integrity。

运行：
    scripts/run_rebuild.sh tests/test_radix_cache.py
"""

from __future__ import annotations

import torch

from minisgl.kvcache.radix_cache import RadixPrefixCache


def make_cache(page_size: int = 1) -> RadixPrefixCache:
    return RadixPrefixCache(torch.device("cpu"), page_size)


def i32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32)


def test_insert_match_and_split() -> None:
    cache = make_cache()
    assert cache.size_info.total_size == 0

    result = cache.insert_prefix(
        torch.tensor([1, 2, 3, 4]),
        i32([10, 11, 12, 13]),
    )
    assert result.cached_len == 0          # 插入前没有命中
    assert result.handle.cached_len == 4
    assert cache.size_info.evictable_size == 4

    # 匹配到第 3 个 token 后分叉：节点会被 split
    match = cache.match_prefix(torch.tensor([1, 2, 3, 5])).cuda_handle
    assert match.cached_len == 3
    assert match.get_matched_indices().tolist() == [10, 11, 12]

    # 分裂不改变总大小
    assert cache.size_info.evictable_size == 4
    cache.check_integrity()


def test_insert_shared_prefix_with_new_suffix() -> None:
    cache = make_cache()
    cache.insert_prefix(
        torch.tensor([1, 2, 3, 4]),
        i32([10, 11, 12, 13]),
    )

    # 前 3 个 token 已存在，只插入 [5, 6]
    result = cache.insert_prefix(
        torch.tensor([1, 2, 3, 5, 6]),
        i32([20, 21, 22, 23, 24]),
    )
    assert result.cached_len == 3
    assert result.handle.cached_len == 5
    assert result.handle.get_matched_indices().tolist() == [
        10, 11, 12, 23, 24
    ]
    # 长度：3 + 1（旧分支 4）+ 2（新分支 5,6）= 6
    assert cache.size_info.evictable_size == 6
    cache.check_integrity()


def test_lock_protects_prefix() -> None:
    cache = make_cache()
    cache.insert_prefix(torch.tensor([1, 2, 3]), i32([0, 1, 2]))
    cache.insert_prefix(torch.tensor([4, 5]), i32([3, 4]))

    handle = cache.match_prefix(torch.tensor([1, 2, 3])).cuda_handle
    assert handle.cached_len == 3

    cache.lock_handle(handle)
    info = cache.size_info
    assert info.protected_size == 3
    assert info.evictable_size == 2

    # 只能淘汰未锁定的 [4, 5]
    evicted = cache.evict(2)
    assert evicted.tolist() == [3, 4]
    assert cache.size_info.evictable_size == 0
    assert cache.size_info.protected_size == 3

    # 再淘汰会失败，因为剩下的被锁住
    try:
        cache.evict(1)
    except AssertionError:
        pass
    else:
        raise AssertionError("被锁定的前缀不应该被淘汰")

    cache.lock_handle(handle, unlock=True)
    assert cache.size_info.evictable_size == 3
    assert cache.size_info.protected_size == 0
    cache.check_integrity()


def test_evict_is_lru() -> None:
    cache = make_cache()
    old = cache.insert_prefix(torch.tensor([1, 2]), i32([0, 1])).handle
    new = cache.insert_prefix(torch.tensor([3, 4]), i32([2, 3])).handle

    # 手动设置时间戳，保证 old 更老
    old.node.timestamp = 1
    new.node.timestamp = 2

    evicted = cache.evict(2)
    # 应该先淘汰老节点 [1, 2]
    assert evicted.tolist() == [0, 1]
    assert cache.size_info.evictable_size == 2
    cache.check_integrity()


def test_page_size_alignment() -> None:
    cache = make_cache(page_size=4)

    # 10 个 token 只能插入前 8 个（整页）
    result = cache.insert_prefix(
        torch.arange(10),
        i32(range(100, 110)),
    )
    assert result.handle.cached_len == 8
    assert cache.size_info.evictable_size == 8

    # 匹配 6 个 -> 向下对齐到 4
    match = cache.match_prefix(torch.arange(6)).cuda_handle
    assert match.cached_len == 4
    assert match.get_matched_indices().tolist() == [100, 101, 102, 103]

    cache.check_integrity()


def test_reset() -> None:
    cache = make_cache()
    cache.insert_prefix(torch.tensor([1, 2, 3]), i32([0, 1, 2]))
    assert cache.size_info.total_size == 3

    cache.reset()
    assert cache.size_info.total_size == 0
    assert cache.match_prefix(torch.tensor([1, 2, 3])).cuda_handle.cached_len == 0
    cache.check_integrity()


def main() -> None:
    test_insert_match_and_split()
    test_insert_shared_prefix_with_new_suffix()
    test_lock_protects_prefix()
    test_evict_is_lru()
    test_page_size_alignment()
    test_reset()
    print("ALL PASS")


if __name__ == "__main__":
    main()
