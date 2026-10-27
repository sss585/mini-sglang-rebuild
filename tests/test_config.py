"""M1 第一步：HF Qwen3Config -> ModelConfig 的字段映射。

运行（此时应报 ModuleNotFoundError，这就是 RED）：
    scripts/run_rebuild.sh tests/test_config.py
"""

from __future__ import annotations

from transformers import Qwen3Config

from minisgl.models.config import ModelConfig, RotaryConfig


def make_qwen3_0_6b_config() -> Qwen3Config:
    """构造与 Qwen/Qwen3-0.6B 的 config.json 一致的配置（不联网）。"""
    return Qwen3Config(
        vocab_size=151936,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=True,
        rope_theta=1_000_000.0,
        max_position_embeddings=40960,
        architectures=["Qwen3ForCausalLM"],
    )


def test_qwen3_0_6b_field_mapping() -> None:
    cfg = ModelConfig.from_hf(make_qwen3_0_6b_config())

    assert cfg.num_layers == 28
    assert cfg.num_qo_heads == 16
    assert cfg.num_kv_heads == 8
    assert cfg.head_dim == 128
    assert cfg.hidden_size == 1024
    assert cfg.vocab_size == 151936
    assert cfg.intermediate_size == 3072
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.hidden_act == "silu"
    assert cfg.tie_word_embeddings is True
    assert cfg.model_type == "qwen3"
    assert cfg.architectures == ["Qwen3ForCausalLM"]
    assert cfg.is_moe is False


def test_qwen3_0_6b_rotary_config() -> None:
    cfg = ModelConfig.from_hf(make_qwen3_0_6b_config())
    rotary = cfg.rotary_config

    assert isinstance(rotary, RotaryConfig)
    assert rotary.head_dim == 128
    assert rotary.rotary_dim == 128
    assert rotary.base == 1_000_000.0
    assert rotary.max_position == 40960
    assert rotary.scaling is None


def main() -> None:
    test_qwen3_0_6b_field_mapping()
    test_qwen3_0_6b_rotary_config()
    print("ALL PASS")


if __name__ == "__main__":
    main()
