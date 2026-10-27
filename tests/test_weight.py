"""M1: weight.py 的参数名映射与融合。

用一个手工构造的小 checkpoint 测试，不依赖 1.2GB 的真实模型。

运行（此时应报 ModuleNotFoundError，这就是 RED）：
    scripts/run_rebuild.sh tests/test_weight.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from minisgl.models.weight import load_weight


def make_tiny_checkpoint(folder: Path) -> dict[str, torch.Tensor]:
    """构造一个形状自洽的小 checkpoint。

    hidden=4, q_out=8, kv_out=4, intermediate=6。
    每个张量填不同的常数，方便断言融合后的拼接顺序。
    """
    hidden, q_out, kv_out, inter = 4, 8, 4, 6
    tensors = {
        "model.embed_tokens.weight": torch.arange(32, dtype=torch.float32).reshape(8, hidden),
        "model.layers.0.input_layernorm.weight": torch.ones(hidden),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(hidden),
        "model.layers.0.self_attn.q_proj.weight": torch.full((q_out, hidden), 1.0),
        "model.layers.0.self_attn.k_proj.weight": torch.full((kv_out, hidden), 2.0),
        "model.layers.0.self_attn.v_proj.weight": torch.full((kv_out, hidden), 3.0),
        "model.layers.0.self_attn.o_proj.weight": torch.full((hidden, q_out), 4.0),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(2),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(2),
        "model.layers.0.mlp.gate_proj.weight": torch.full((inter, hidden), 5.0),
        "model.layers.0.mlp.up_proj.weight": torch.full((inter, hidden), 6.0),
        "model.layers.0.mlp.down_proj.weight": torch.full((hidden, inter), 7.0),
        "model.norm.weight": torch.ones(hidden),
        "lm_head.weight": torch.full((8, hidden), 8.0),
    }
    save_file(tensors, str(folder / "model.safetensors"))
    return tensors


def test_qkv_and_gate_up_are_merged() -> None:
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        make_tiny_checkpoint(folder)
        loaded = dict(load_weight(str(folder), torch.device("cpu")))

    qkv = loaded["model.layers.0.self_attn.qkv_proj.weight"]
    assert qkv.shape == (16, 4)
    assert torch.all(qkv[:8] == 1.0)      # q
    assert torch.all(qkv[8:12] == 2.0)    # k
    assert torch.all(qkv[12:] == 3.0)     # v

    gate_up = loaded["model.layers.0.mlp.gate_up_proj.weight"]
    assert gate_up.shape == (12, 4)
    assert torch.all(gate_up[:6] == 5.0)  # gate
    assert torch.all(gate_up[6:] == 6.0)  # up

    # 融合前的名字不应该再出现。
    # 注意不能直接用子串判断："qkv_proj" 里包含 "v_proj"；
    # 按点号切分后比较完整段名才准确。
    segments = {part for name in loaded for part in name.split(".")}
    assert segments.isdisjoint({"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"})


def test_other_tensors_pass_through_unchanged() -> None:
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        original = make_tiny_checkpoint(folder)
        loaded = dict(load_weight(str(folder), torch.device("cpu")))

    passthrough = [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]
    for name in passthrough:
        assert name in loaded, name
        assert torch.equal(loaded[name], original[name]), name

    # 原始 14 个 key：q/k/v 3 个合成 1 个（-2），gate/up 2 个合成 1 个（-1）
    assert len(loaded) == 14 - 3


def main() -> None:
    test_qkv_and_gate_up_are_merged()
    test_other_tensors_pass_through_unchanged()
    print("ALL PASS")


if __name__ == "__main__":
    main()
