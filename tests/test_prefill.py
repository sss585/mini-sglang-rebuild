"""M4: PrefillManager 的 chunked prefill 单元测试（不需要 GPU）。

覆盖：
1. 长 prompt 被切成多块，每块不超过 token budget；
2. 续块复用同一个 table 行；
3. 最后一块是普通 Req，可以采样；
4. 多个请求共享预算；
5. table 行不够时，后面的请求等待下一轮。

运行：
    scripts/run_rebuild.sh tests/test_prefill.py
"""

from __future__ import annotations

import torch

from minisgl.core import SamplingParams
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import ChunkedReq, PrefillManager
from minisgl.scheduler.table import TableManager
from minisgl.scheduler.utils import PendingReq


def make_managers(max_running: int = 4, max_seq_len: int = 32):
    """构造一套最小调度组件。

    用 naive cache（永远不命中）隔离前缀复用，
    这样测试只关注 chunk 切分本身。
    """
    page_table = torch.zeros(
        (max_running + 1, max_seq_len), dtype=torch.int32
    )
    cache_manager = CacheManager(
        num_pages=max_running * max_seq_len,
        page_size=1,
        page_table=page_table,
        cache_type="naive",
    )
    table_manager = TableManager(max_running, page_table)
    decode_manager = DecodeManager(page_size=1)
    prefill_manager = PrefillManager(
        cache_manager, table_manager, decode_manager
    )
    return prefill_manager, table_manager


def make_pending(uid: int, length: int, max_tokens: int = 2) -> PendingReq:
    return PendingReq(
        uid=uid,
        input_ids=torch.arange(length),
        sampling_params=SamplingParams(max_tokens=max_tokens),
    )


def test_chunked_req_cannot_decode_or_append() -> None:
    req = ChunkedReq(
        input_ids=torch.arange(2),
        table_idx=0,
        cached_len=0,
        output_len=1,
        uid=0,
        sampling_params=SamplingParams(),
    )
    assert not req.can_decode

    try:
        req.append_host(torch.tensor([1]))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("ChunkedReq.append_host 应该抛 NotImplementedError")


def test_single_request_is_split_into_chunks() -> None:
    manager, table = make_managers()
    manager.add_one_req(make_pending(uid=0, length=10))

    # 第 1 块：token 0..3
    batch1 = manager.schedule_next_batch(token_budget=4)
    assert batch1 is not None
    req1 = batch1.reqs[0]
    assert isinstance(req1, ChunkedReq)
    assert (req1.cached_len, req1.device_len, req1.extend_len) == (0, 4, 4)
    assert len(manager.pending_list) == 1
    assert manager.pending_list[0].chunked_req is req1

    req1.complete_one()  # 模拟 engine 本步结束

    # 第 2 块：token 4..7，复用同一行
    batch2 = manager.schedule_next_batch(token_budget=4)
    assert batch2 is not None
    req2 = batch2.reqs[0]
    assert isinstance(req2, ChunkedReq)
    assert (req2.cached_len, req2.device_len, req2.extend_len) == (4, 8, 4)
    assert req2.table_idx == req1.table_idx

    req2.complete_one()

    # 第 3 块：token 8..9，是最后一块，变成普通 Req
    batch3 = manager.schedule_next_batch(token_budget=4)
    assert batch3 is not None
    req3 = batch3.reqs[0]
    assert not isinstance(req3, ChunkedReq)
    assert (req3.cached_len, req3.device_len, req3.extend_len) == (8, 10, 2)

    # 整条 prompt 已 prefill 完，等待队列清空
    assert manager.pending_list == []
    # 行号要等请求彻底结束才由 Scheduler 归还，这里仍是已占用
    assert table.available_size == 3


def test_budget_is_shared_by_multiple_requests() -> None:
    manager, table = make_managers()
    manager.add_one_req(make_pending(uid=0, length=6))
    manager.add_one_req(make_pending(uid=1, length=4))

    # 预算 8：req0 用掉 6，req1 只能切 2。
    batch1 = manager.schedule_next_batch(token_budget=8)
    assert batch1 is not None
    req0, req1 = batch1.reqs
    assert [req.extend_len for req in batch1.reqs] == [6, 2]
    assert not isinstance(req0, ChunkedReq)  # req0 整段 prefill 完
    assert isinstance(req1, ChunkedReq)      # req1 只算了一块
    assert len(manager.pending_list) == 1
    assert manager.pending_list[0].uid == 1
    assert table.available_size == 2         # 两个请求各占一行

    for req in batch1.reqs:
        req.complete_one()

    # 下一轮继续 req1 的剩余 2 个 token，复用同一行，不再分配
    batch2 = manager.schedule_next_batch(token_budget=8)
    assert batch2 is not None
    req2 = batch2.reqs[0]
    assert not isinstance(req2, ChunkedReq)
    assert (req2.cached_len, req2.device_len) == (2, 4)
    assert req2.table_idx == req1.table_idx
    assert table.available_size == 2
    assert manager.pending_list == []


def test_no_free_table_row_blocks_new_request() -> None:
    manager, table = make_managers(max_running=1)
    manager.add_one_req(make_pending(uid=0, length=2))
    manager.add_one_req(make_pending(uid=1, length=2))

    # 只有一行：req0 能进，req1 必须等。
    batch1 = manager.schedule_next_batch(token_budget=4)
    assert batch1 is not None
    assert [req.uid for req in batch1.reqs] == [0]
    assert table.available_size == 0
    assert len(manager.pending_list) == 1

    # 模拟 Scheduler 在 req0 结束后归还行号。
    table.free(batch1.reqs[0].table_idx)

    batch2 = manager.schedule_next_batch(token_budget=4)
    assert batch2 is not None
    assert [req.uid for req in batch2.reqs] == [1]


def main() -> None:
    test_chunked_req_cannot_decode_or_append()
    test_single_request_is_split_into_chunks()
    test_budget_is_shared_by_multiple_requests()
    test_no_free_table_row_blocks_new_request()
    print("ALL PASS")


if __name__ == "__main__":
    main()
