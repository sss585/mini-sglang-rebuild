"""M1: layers/norm.py 的 RMSNorm。

对照对象：
1. 手写的公式（fp32）
2. HF 的 Qwen3RMSNorm（bf16，真实使用场景）

运行（此时应报 ModuleNotFoundError，这就是 RED）：
    scripts/run_rebuild.sh tests/test_norm.py
"""

from __future__ import annotations

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from minisgl.layers.norm import RMSNorm


def test_matches_manual_formula_fp32() -> None:
    torch.manual_seed(0)
    hidden = 16
    x = torch.randn(2, 7, hidden)
    eps = 1e-6

    norm = RMSNorm(hidden, eps=eps)
    norm.weight = torch.randn(hidden)  # 故意不用全 1，避免巧合

    expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * norm.weight
    assert torch.allclose(norm(x), expected, atol=1e-6)


def test_matches_hf_in_bf16() -> None:
    torch.manual_seed(0)
    hidden = 1024
    x = torch.randn(2, 5, hidden, dtype=torch.bfloat16)

    ours = RMSNorm(hidden, eps=1e-6)
    hf = Qwen3RMSNorm(hidden, eps=1e-6).to(torch.bfloat16)
    ours.weight = hf.weight.detach().clone()

    with torch.no_grad():
        out_ours = ours(x)
        out_hf = hf(x)

    assert out_ours.dtype == torch.bfloat16
    assert torch.allclose(out_ours, out_hf, atol=1e-2, rtol=1e-2)


def test_state_dict_contains_only_weight() -> None:
    assert set(RMSNorm(8).state_dict()) == {"weight"}


def main() -> None:
    test_matches_manual_formula_fp32()
    test_matches_hf_in_bf16()
    test_state_dict_contains_only_weight()
    print("ALL PASS")


if __name__ == "__main__":
    main()
