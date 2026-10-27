"""M1: layers/rotary.py 的 RoPE。

对照对象：
1. 手算的 cos/sin 缓存布局（前一半 cos，后一半 sin）
2. HF Qwen3 的 Qwen3RotaryEmbedding + apply_rotary_pos_emb（前后半维旋转）

运行（此时应报 ModuleNotFoundError，这就是 RED）：
    scripts/run_rebuild.sh tests/test_rotary.py
"""

from __future__ import annotations

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)

from minisgl.layers.rotary import RotaryEmbedding, get_rope

HEAD_DIM = 8
MAX_POS = 16
BASE = 10000.0


def make_rope() -> RotaryEmbedding:
    return RotaryEmbedding(
        head_size=HEAD_DIM,
        rotary_dim=HEAD_DIM,
        max_position_embeddings=MAX_POS,
        base=BASE,
    )


def test_cache_layout() -> None:
    """缓存形状 [max_pos, head_dim]，前一半 cos，后一半 sin。"""
    rope = make_rope()
    assert rope._cos_sin_cache.shape == (MAX_POS, HEAD_DIM)

    inv_freq = 1.0 / (
        BASE ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    )
    freqs = torch.outer(torch.arange(MAX_POS, dtype=torch.float32), inv_freq)
    expected = torch.cat((freqs.cos(), freqs.sin()), dim=-1)

    assert torch.allclose(rope._cos_sin_cache, expected, atol=1e-6)


def test_matches_hf_half_split() -> None:
    """q/k 形状 [seq, heads, head_dim]，与 HF 的结果对齐。"""
    torch.manual_seed(0)
    seq, n_q, n_kv = 5, 2, 1
    positions = torch.arange(seq)
    q = torch.randn(seq, n_q, HEAD_DIM)
    k = torch.randn(seq, n_kv, HEAD_DIM)

    q_ours, k_ours = make_rope()(positions, q, k)

    cfg = Qwen3Config(
        head_dim=HEAD_DIM,
        hidden_size=16,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        rope_theta=BASE,
        max_position_embeddings=MAX_POS,
    )
    hf_rope = Qwen3RotaryEmbedding(cfg)
    q_hf = q.permute(1, 0, 2).unsqueeze(0)  # [1, n_q, seq, D]
    k_hf = k.permute(1, 0, 2).unsqueeze(0)  # [1, n_kv, seq, D]
    cos, sin = hf_rope(q_hf, positions.unsqueeze(0))
    q_ref, k_ref = apply_rotary_pos_emb(q_hf, k_hf, cos, sin, unsqueeze_dim=1)
    q_ref = q_ref.squeeze(0).permute(1, 0, 2)
    k_ref = k_ref.squeeze(0).permute(1, 0, 2)

    assert torch.allclose(q_ours, q_ref, atol=1e-5)
    assert torch.allclose(k_ours, k_ref, atol=1e-5)


def test_positions_are_respected() -> None:
    """positions 里的每个位置独立生效，不是简单地用 0..T-1。"""
    torch.manual_seed(1)
    rope = make_rope()
    q = torch.randn(3, 1, HEAD_DIM)
    k = torch.randn(3, 1, HEAD_DIM)
    positions = torch.tensor([3, 1, 0])

    q_out, k_out = rope(positions, q, k)

    for i, p in enumerate(positions.tolist()):
        q_i, k_i = rope(torch.tensor([p]), q[i : i + 1], k[i : i + 1])
        assert torch.allclose(q_out[i : i + 1], q_i, atol=1e-6)
        assert torch.allclose(k_out[i : i + 1], k_i, atol=1e-6)


def test_get_rope_is_cached() -> None:
    a = get_rope(HEAD_DIM, HEAD_DIM, MAX_POS, BASE, None)
    b = get_rope(HEAD_DIM, HEAD_DIM, MAX_POS, BASE, None)
    assert a is b


def main() -> None:
    test_cache_layout()
    test_matches_hf_half_split()
    test_positions_are_respected()
    test_get_rope_is_cached()
    print("ALL PASS")


if __name__ == "__main__":
    main()
