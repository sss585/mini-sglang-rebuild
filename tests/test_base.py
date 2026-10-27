"""M1: layers/base.py 的参数命名与加载。

运行（此时应报 ModuleNotFoundError，这就是 RED）：
    scripts/run_rebuild.sh tests/test_base.py
"""

from __future__ import annotations

import torch

from minisgl.layers.base import BaseOP, OPList, StateLessOP


class _Linear(BaseOP):
    """测试用最小算子：两个普通张量属性。"""

    def __init__(self, in_features: int = 4, out_features: int = 3) -> None:
        self.weight = torch.zeros(out_features, in_features)
        self.bias = torch.zeros(out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T + self.bias


class _Block(BaseOP):
    """嵌套结构，用来验证前缀递归。"""

    def __init__(self) -> None:
        self.linear = _Linear()
        self._cache = torch.zeros(99)  # 下划线开头：应被忽略

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def test_state_dict_uses_dotted_names() -> None:
    state = _Block().state_dict()
    assert set(state) == {"linear.weight", "linear.bias"}
    assert state["linear.weight"].shape == (3, 4)


def test_state_dict_applies_prefix() -> None:
    state = _Block().state_dict(prefix="model.layers.0")
    assert set(state) == {
        "model.layers.0.linear.weight",
        "model.layers.0.linear.bias",
    }


def test_load_state_dict_replaces_tensors() -> None:
    block = _Block()
    new = {
        "linear.weight": torch.ones(3, 4),
        "linear.bias": torch.full((3,), 2.0),
    }
    block.load_state_dict(dict(new))
    assert torch.equal(block.linear.weight, new["linear.weight"])
    assert torch.equal(block.linear.bias, new["linear.bias"])


def test_load_state_dict_rejects_unexpected_keys() -> None:
    block = _Block()
    state = {
        "linear.weight": torch.ones(3, 4),
        "linear.bias": torch.ones(3),
        "oops": torch.zeros(1),
    }
    try:
        block.load_state_dict(state)
    except RuntimeError as exc:
        assert "Unexpected keys" in str(exc)
    else:
        raise AssertionError("多余的 key 应该报错")


def test_stateless_op_has_no_state() -> None:
    op = StateLessOP()
    assert op.state_dict() == {}
    op.load_state_dict({})  # 空 dict 合法

    try:
        op.load_state_dict({"x": torch.zeros(1)})
    except RuntimeError as exc:
        assert "Unexpected keys" in str(exc)
    else:
        raise AssertionError("StateLessOP 不应该接受任何 key")


def test_oplist_uses_index_prefix() -> None:
    ops = OPList([_Linear(), _Linear()])
    state = ops.state_dict(prefix="layers")
    assert set(state) == {
        "layers.0.weight",
        "layers.0.bias",
        "layers.1.weight",
        "layers.1.bias",
    }

    new = {key: torch.ones_like(value) for key, value in state.items()}
    ops.load_state_dict(dict(new), prefix="layers")
    assert torch.equal(ops.op_list[0].weight, new["layers.0.weight"])
    assert torch.equal(ops.op_list[1].weight, new["layers.1.weight"])


def main() -> None:
    test_state_dict_uses_dotted_names()
    test_state_dict_applies_prefix()
    test_load_state_dict_replaces_tensors()
    test_load_state_dict_rejects_unexpected_keys()
    test_stateless_op_has_no_state()
    test_oplist_uses_index_prefix()
    print("ALL PASS")


if __name__ == "__main__":
    main()
