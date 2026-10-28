"""M2: core.py 的 Context / Req / Batch。

M2 的 Req/Batch 只包含 attention 需要的字段；
M3 会再加入 SamplingParams、cache_handle、padded_reqs 等。

运行（RED）：
    scripts/run_rebuild.sh tests/test_core.py
"""

from __future__ import annotations

import torch

from minisgl.core import (
    Batch,
    Context,
    Req,
    get_global_ctx,
    set_global_ctx,
)


def make_req() -> Req:
    return Req(
        input_ids=torch.tensor([10, 11, 12]),
        table_idx=0,
        cached_len=0,
        output_len=2,
        uid=7,
    )


def test_context_holds_runtime_objects() -> None:
    ctx = Context(page_size=4)
    assert ctx.page_size == 4

    ctx.page_table = torch.zeros((2, 8), dtype=torch.int32)
    ctx.kv_cache = object()
    ctx.attn_backend = object()

    assert ctx.page_table.shape == (2, 8)
    assert ctx.kv_cache is not None
    assert ctx.attn_backend is not None


def test_req_lengths_and_progress() -> None:
    req = make_req()

    assert req.device_len == 3          # 当前序列长度
    assert req.max_device_len == 5      # 3 + output_len 2
    assert req.extend_len == 3          # 本步要算 3 个 token
    assert req.remain_len == 2          # 还能生成 2 个
    assert req.can_decode

    # 生成一个 token 之后：先追加到 input_ids，再推进长度
    req.append_host(torch.tensor([13]))
    req.complete_one()

    assert torch.equal(req.input_ids, torch.tensor([10, 11, 12, 13]))
    assert req.cached_len == 3
    assert req.device_len == 4
    assert req.extend_len == 1          # 下一步只算 1 个新 token


def test_batch_phase_and_size() -> None:
    req = make_req()
    batch = Batch(reqs=[req], phase="prefill")

    assert batch.is_prefill
    assert not batch.is_decode
    assert batch.size == 1


def test_forward_batch_context_manager() -> None:
    ctx = Context(page_size=1)
    batch = Batch(reqs=[make_req()], phase="prefill")

    assert ctx._batch is None
    with ctx.forward_batch(batch):
        assert ctx.batch is batch
    assert ctx._batch is None


def test_global_ctx_roundtrip() -> None:
    ctx = Context(page_size=1)
    set_global_ctx(ctx)
    assert get_global_ctx() is ctx


def main() -> None:
    test_context_holds_runtime_objects()
    test_req_lengths_and_progress()
    test_batch_phase_and_size()
    test_forward_batch_context_manager()
    test_global_ctx_roundtrip()
    print("ALL PASS")


if __name__ == "__main__":
    main()
