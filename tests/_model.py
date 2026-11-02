"""测试共用的 Qwen3-0.6B 加载器。

只加载一次（模块级缓存），避免每个测试重复读 1.2GB 权重。
"""

from __future__ import annotations

import os

import torch
from transformers import Qwen3Config

from minisgl.models.config import ModelConfig
from minisgl.models.qwen3 import Qwen3ForCausalLM
from minisgl.models.weight import load_weight

MODEL_PATH = os.environ.get(
    "MINISGL_MODEL_PATH",
    "/home/sxs/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
)

_MODEL: Qwen3ForCausalLM | None = None
_CONFIG: ModelConfig | None = None
_DEVICE: torch.device | None = None


def get_model() -> tuple[Qwen3ForCausalLM, ModelConfig, torch.device]:
    global _MODEL, _CONFIG, _DEVICE
    if _MODEL is not None:
        return _MODEL, _CONFIG, _DEVICE  # type: ignore[return-value]

    if not torch.cuda.is_available():
        raise RuntimeError("这个测试需要 CUDA")

    _DEVICE = torch.device("cuda")
    hf_config = Qwen3Config.from_pretrained(MODEL_PATH, local_files_only=True)
    _CONFIG = ModelConfig.from_hf(hf_config)

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(_DEVICE):
            model = Qwen3ForCausalLM(_CONFIG)
    finally:
        torch.set_default_dtype(old_dtype)

    model.load_state_dict(dict(load_weight(MODEL_PATH, _DEVICE)))
    _MODEL = model
    return model, _CONFIG, _DEVICE


__all__ = ["MODEL_PATH", "get_model"]
