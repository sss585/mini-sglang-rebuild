"""M1: layers/activation.py 的 silu_and_mul / gelu_and_mul。

运行（RED）：
    scripts/run_rebuild.sh tests/test_activation.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minisgl.layers.activation import gelu_and_mul, silu_and_mul


def test_silu_and_mul() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8)
    gate, up = x[..., :4], x[..., 4:]

    expected = F.silu(gate) * up
    out = silu_and_mul(x)

    assert out.shape == (2, 3, 4)
    assert torch.allclose(out, expected, atol=1e-6)


def test_silu_and_mul_out_buffer() -> None:
    torch.manual_seed(0)
    x = torch.randn(4)
    out = torch.empty(2)

    returned = silu_and_mul(x, out=out)

    assert returned is out
    assert torch.allclose(out, F.silu(x[:2]) * x[2:])


def test_gelu_and_mul() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8)
    gate, up = x[..., :4], x[..., 4:]

    expected = F.gelu(gate) * up
    out = gelu_and_mul(x)

    assert torch.allclose(out, expected, atol=1e-6)


def main() -> None:
    test_silu_and_mul()
    test_silu_and_mul_out_buffer()
    test_gelu_and_mul()
    print("ALL PASS")


if __name__ == "__main__":
    main()
