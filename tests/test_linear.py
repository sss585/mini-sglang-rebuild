"""M1: layers/linear.py 的 LinearReplicated。

运行（RED）：
    scripts/run_rebuild.sh tests/test_linear.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minisgl.layers.linear import LinearReplicated


def test_linear_without_bias() -> None:
    torch.manual_seed(0)
    lin = LinearReplicated(input_size=4, output_size=3, has_bias=False)
    lin.weight = torch.randn(3, 4)

    x = torch.randn(2, 5, 4)
    out = lin(x)

    assert out.shape == (2, 5, 3)
    assert torch.allclose(out, F.linear(x, lin.weight), atol=1e-6)
    assert set(lin.state_dict()) == {"weight"}


def test_linear_with_bias() -> None:
    torch.manual_seed(0)
    lin = LinearReplicated(input_size=4, output_size=3, has_bias=True)
    lin.weight = torch.randn(3, 4)
    lin.bias = torch.randn(3)

    x = torch.randn(7, 4)
    out = lin(x)

    assert torch.allclose(out, F.linear(x, lin.weight, lin.bias), atol=1e-6)
    assert set(lin.state_dict()) == {"weight", "bias"}


def test_bias_none_is_not_in_state_dict() -> None:
    lin = LinearReplicated(4, 3, has_bias=False)
    assert lin.bias is None
    assert "bias" not in lin.state_dict()


def main() -> None:
    test_linear_without_bias()
    test_linear_with_bias()
    test_bias_none_is_not_in_state_dict()
    print("ALL PASS")


if __name__ == "__main__":
    main()
