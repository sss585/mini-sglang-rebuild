"""M2: attention/torch_ref.py 的 paged attention。

用小尺寸手工数据验证：
1. 按 page table gather K/V（页位置故意打散）
2. prefill 的因果 mask
3. decode（q_len=1）
4. GQA（q heads > kv heads）
5. page_size 不影响结果

运行（RED）：
    scripts/run_rebuild.sh tests/test_attention.py
"""

from __future__ import annotations

import math

import torch

from minisgl.attention.torch_ref import TorchRefBackend
from minisgl.core import Batch, Context, Req, reset_global_ctx, set_global_ctx
from minisgl.kvcache.mha_pool import MHAKVCache

HIDDEN_HEAD_DIM = 2
NUM_QO_HEADS = 2
NUM_KV_HEADS = 1
NUM_SLOTS = 8


def make_context(page_size: int) -> Context:
    reset_global_ctx()
    num_pages = NUM_SLOTS // page_size

    ctx = Context(page_size=page_size)
    ctx.kv_cache = MHAKVCache(
        num_kv_heads=NUM_KV_HEADS,
        num_layers=1,
        head_dim=HIDDEN_HEAD_DIM,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    ctx.attn_backend = TorchRefBackend()
    ctx.page_table = torch.zeros((2, 16), dtype=torch.int32)
    set_global_ctx(ctx)
    return ctx


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cached_len: int,
) -> torch.Tensor:
    """q [q_len, Hq, D]，k/v [kv_len, Hkv, D]，返回 [q_len, Hq, D]。"""
    repeat = NUM_QO_HEADS // NUM_KV_HEADS
    k = k.repeat_interleave(repeat, dim=1)  # [kv_len, Hq, D]
    v = v.repeat_interleave(repeat, dim=1)

    q_len, kv_len = q.shape[0], k.shape[0]
    q_pos = torch.arange(q_len) + cached_len
    k_pos = torch.arange(kv_len)
    mask = k_pos[None, :] <= q_pos[:, None]

    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(HIDDEN_HEAD_DIM)
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, v)


def test_prefill_gathers_scattered_pages_and_applies_causal_mask() -> None:
    ctx = make_context(page_size=2)
    torch.manual_seed(0)

    # page_size=2，物理位置故意打散：5,0,7,2
    physical = [5, 0, 7, 2]
    ctx.page_table[0, :4] = torch.tensor(physical, dtype=torch.int32)

    req = Req(
        input_ids=torch.arange(4),
        table_idx=0,
        cached_len=0,
        output_len=4,
    )
    batch = Batch(reqs=[req], phase="prefill")
    batch.input_ids = torch.arange(4)
    batch.positions = torch.arange(4)
    batch.out_loc = torch.tensor(physical, dtype=torch.int32)
    ctx.attn_backend.prepare_metadata(batch)

    q = torch.randn(4, NUM_QO_HEADS, HIDDEN_HEAD_DIM)
    k = torch.randn(4, NUM_KV_HEADS, HIDDEN_HEAD_DIM)
    v = torch.randn(4, NUM_KV_HEADS, HIDDEN_HEAD_DIM)

    with ctx.forward_batch(batch):
        out = ctx.attn_backend.forward(q, k, v, layer_id=0, batch=batch)

    ref = reference_attention(q, k, v, cached_len=0)
    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()


def test_decode_attends_to_all_cached_tokens() -> None:
    ctx = make_context(page_size=2)
    torch.manual_seed(1)

    physical = [5, 0, 7, 2]
    ctx.page_table[0, :4] = torch.tensor(physical, dtype=torch.int32)

    # 先 prefill 4 个 token，把它们的 K/V 写进池
    req = Req(input_ids=torch.arange(4), table_idx=0, cached_len=0, output_len=4)
    batch = Batch(reqs=[req], phase="prefill")
    batch.input_ids = torch.arange(4)
    batch.positions = torch.arange(4)
    batch.out_loc = torch.tensor(physical, dtype=torch.int32)
    ctx.attn_backend.prepare_metadata(batch)

    q = torch.randn(4, NUM_QO_HEADS, HIDDEN_HEAD_DIM)
    k = torch.randn(4, NUM_KV_HEADS, HIDDEN_HEAD_DIM)
    v = torch.randn(4, NUM_KV_HEADS, HIDDEN_HEAD_DIM)
    with ctx.forward_batch(batch):
        ctx.attn_backend.forward(q, k, v, layer_id=0, batch=batch)

    # 第 5 个 token：位置 4，写到新的物理位置 4
    new_physical = 4
    ctx.page_table[0, 4] = new_physical

    req2 = Req(
        input_ids=torch.arange(5),
        table_idx=0,
        cached_len=4,
        output_len=4,
    )
    dec = Batch(reqs=[req2], phase="decode")
    dec.input_ids = torch.tensor([4])
    dec.positions = torch.tensor([4])
    dec.out_loc = torch.tensor([new_physical], dtype=torch.int32)
    ctx.attn_backend.prepare_metadata(dec)

    q2 = torch.randn(1, NUM_QO_HEADS, HIDDEN_HEAD_DIM)
    k2 = torch.randn(1, NUM_KV_HEADS, HIDDEN_HEAD_DIM)
    v2 = torch.randn(1, NUM_KV_HEADS, HIDDEN_HEAD_DIM)
    with ctx.forward_batch(dec):
        out = ctx.attn_backend.forward(q2, k2, v2, layer_id=0, batch=dec)

    # 参考：拼上新的 K/V，按物理位置 gather 后做全注意力
    k_all = torch.cat([k, k2], dim=0)
    v_all = torch.cat([v, v2], dim=0)
    ref = reference_attention(q2, k_all, v_all, cached_len=4)

    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()


def test_page_size_does_not_change_result() -> None:
    torch.manual_seed(2)
    q = torch.randn(4, NUM_QO_HEADS, HIDDEN_HEAD_DIM)
    k = torch.randn(4, NUM_KV_HEADS, HIDDEN_HEAD_DIM)
    v = torch.randn(4, NUM_KV_HEADS, HIDDEN_HEAD_DIM)
    physical = [0, 1, 2, 3]

    results = []
    for page_size in (1, 2):
        ctx = make_context(page_size)
        ctx.page_table[0, :4] = torch.tensor(physical, dtype=torch.int32)
        req = Req(input_ids=torch.arange(4), table_idx=0, cached_len=0, output_len=4)
        batch = Batch(reqs=[req], phase="prefill")
        batch.input_ids = torch.arange(4)
        batch.positions = torch.arange(4)
        batch.out_loc = torch.tensor(physical, dtype=torch.int32)
        ctx.attn_backend.prepare_metadata(batch)

        with ctx.forward_batch(batch):
            results.append(ctx.attn_backend.forward(q, k, v, 0, batch))

    assert torch.allclose(results[0], results[1], atol=1e-6)


def main() -> None:
    test_prefill_gathers_scattered_pages_and_applies_causal_mask()
    test_decode_attends_to_all_cached_tokens()
    test_page_size_does_not_change_result()
    reset_global_ctx()
    print("ALL PASS")


if __name__ == "__main__":
    main()
