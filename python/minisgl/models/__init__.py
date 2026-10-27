"""模型定义与配置。"""

from .base import BaseLLMModel
from .config import ModelConfig, RotaryConfig
from .qwen3 import Qwen3ForCausalLM
from .weight import load_weight


def create_model(config: ModelConfig) -> BaseLLMModel:
    """按 architectures 选择模型类。

    M1 只支持 Qwen3；以后可以像原仓库一样扩展成注册表。
    """
    arch = config.architectures[0] if config.architectures else ""
    if "Qwen3" in arch:
        return Qwen3ForCausalLM(config)
    raise ValueError(f"Unsupported architecture: {arch}")


__all__ = [
    "BaseLLMModel",
    "ModelConfig",
    "RotaryConfig",
    "Qwen3ForCausalLM",
    "create_model",
    "load_weight",
]
