"""Attention 后端。M2 使用 PyTorch 参考实现。"""

from .base import BaseAttnBackend, BaseAttnMetadata
from .torch_ref import TorchRefBackend, TorchRefMetadata

__all__ = [
    "BaseAttnBackend",
    "BaseAttnMetadata",
    "TorchRefBackend",
    "TorchRefMetadata",
]
