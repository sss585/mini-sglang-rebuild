"""M5: CacheManager 的单元测试（不需要 GPU）。

覆盖：
1. allocate_paged 按页分配并正确写 page_table；
2. cache_req 把前缀插入 radix、释放重复页/尾部页；
3. 第二次相同前缀的请求能命中 cached_len；
4. 空闲页不够时触发淘汰，页保持对齐。

运行：
    scripts/run_rebuild.sh tests/test_cache_manager.py
"""

from __future__ import annotations

import torch

from minisgl.core import Req, SamplingParams
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.utils import PendingReq


def make_manager(
    num_pages: int,
    page_size: int,
    max_running: int = 2,
    seq_len: int = 16,
) -> tuple[CacheManager, torch.Tensor]:
    page_table = torch.zeros(
        (max_running + 1, seq_len), dtype=torch.int32
    )
    manager = CacheManager(
        num_pages=num_pages,
        page_size=page_size,
        page_table=page_table,
        cache_type="radix",
    )
    return manager, page_table


def make_pending(uid: int, ids: list[int], max_tokens: int = 2) -> PendingReq:
    return PendingReq(
        uid=uid,
        input_ids=torch.tensor(ids),
        sampling_params=SamplingParams(max_tokens=max_tokens),
    )


def test_allocate_paged_writes_contiguous_pages() -> None:
    manager, page_table = make_manager(num_pages=8, page_size=4)

    # 6 个 token -> 2 页（0..7 写成 0..7）
    req0 = Req(
        input_ids=torch.arange(6),
        table_idx=0,
        cached_len=0,
        output_len=2,
    )
    manager.allocate_paged([req0])
    assert page_table[0, :8].tolist() == list(range(8))

    # 3 个 token -> 1 页（8..11 写成 8..11）
    req1 = Req(
        input_ids=torch.arange(3),
        table_idx=1,
        cached_len=0,
        output_len=1,
    )
    manager.allocate_paged([req1])
    assert page_table[1, :4].tolist() == list(range(8, 12))
    assert len(manager.free_slots) == 5


def test_cache_req_inserts_prefix_and_frees_pages() -> None:
    manager, page_table = make_manager(num_pages=8, page_size=1)

    pending = make_pending(0, [1, 2, 3, 4, 5])
    handle = manager.match_req(pending).cuda_handle
    assert handle.cached_len == 0
    manager.lock(handle)

    req = Req(
        input_ids=torch.tensor([1, 2, 3, 4, 5]),
        table_idx=0,
        cached_len=0,
        output_len=2,
        cache_handle=handle,
    )
    manager.allocate_paged([req])
    assert page_table[0, :5].tolist() == [0, 1, 2, 3, 4]

    # 模拟 prefill 完成：cached_len 推进到 prompt 长度
    req.cached_len = 5
    manager.cache_req(req, finished=True)

    assert manager.prefix_cache.size_info.evictable_size == 5
    assert len(manager.free_slots) == 3
    manager.check_integrity()

    # 相同 prompt 的第二个请求：最后一个 token 不算命中
    again = make_pending(1, [1, 2, 3, 4, 5])
    match = manager.match_req(again).cuda_handle
    assert match.cached_len == 4
    assert match.get_matched_indices().tolist() == [0, 1, 2, 3]


def test_allocation_evicts_when_free_pages_run_out() -> None:
    manager, _ = make_manager(num_pages=4, page_size=4)

    # 先把 4 页全部拿走
    manager._allocate(4)
    assert len(manager.free_slots) == 0

    # 插入 2 页到缓存（可淘汰）
    manager.prefix_cache.insert_prefix(
        torch.arange(8),
        torch.arange(8, dtype=torch.int32),
    )
    assert manager.prefix_cache.size_info.evictable_size == 8

    # 需要 1 页：触发淘汰
    pages = manager._allocate(1)
    assert len(pages) == 1
    # 淘汰后剩下的空闲页必须页对齐
    assert torch.all(manager.free_slots % 4 == 0)
    assert int(pages[0]) % 4 == 0


def test_available_size_accounts_for_free_and_evictable() -> None:
    manager, _ = make_manager(num_pages=4, page_size=4)
    assert manager.available_size == 16

    manager._allocate(1)
    assert manager.available_size == 12

    manager.prefix_cache.insert_prefix(
        torch.arange(4), torch.arange(4, dtype=torch.int32)
    )
    assert manager.available_size == 12 + 4


def main() -> None:
    test_allocate_paged_writes_contiguous_pages()
    test_cache_req_inserts_prefix_and_frees_pages()
    test_allocation_evicts_when_free_pages_run_out()
    test_available_size_accounts_for_free_and_evictable()
    print("ALL PASS")


if __name__ == "__main__":
    main()
