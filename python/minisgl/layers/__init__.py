"""Transformer 基础算子（RMSNorm、RoPE、Linear、Embedding 等）。
layer层---各级算子
随着 M1 的模块逐个实现，这里再补上对外导出。
"""

from .activation import gelu_and_mul, silu_and_mul
from .attention import AttentionLayer
from .base import BaseOP, OPList, StateLessOP
from .embedding import ParallelLMHead, VocabParallelEmbedding
from .linear import (
    LinearReplicated, LinearColParallelMerged, LinearRowParallel,
    LinearQKVMerged, LinearOProj,
)
from .norm import RMSNorm
from .rotary import RotaryEmbedding, get_rope, set_rope_device

__all__ = [
    "BaseOP",
    "StateLessOP",
    "OPList",
    "RMSNorm",
    "RotaryEmbedding",
    "get_rope",
    "set_rope_device",
    "silu_and_mul",
    "gelu_and_mul",
    "VocabParallelEmbedding",
    "ParallelLMHead",
    "LinearReplicated",
    "LinearColParallelMerged",
    "LinearRowParallel",
    "LinearQKVMerged",
    "LinearOProj",
    "AttentionLayer",
]
