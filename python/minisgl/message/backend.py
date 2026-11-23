"""后端（scheduler/engine）消息（M7）。

消息流向：

    tokenizer/前端  --UserMsg-->  scheduler
    scheduler       --DetokenizeMsg-->  detokenizer（在 tokenizer.py 里）
    任意进程        --ExitMsg-->  退出
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch

from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseBackendMsg:
    def encoder(self) -> Dict[str, Any]:
        return serialize_type(self)

    @staticmethod
    def decoder(data: Dict[str, Any]) -> BaseBackendMsg:
        return deserialize_type(globals(), data)


@dataclass
class BatchBackendMsg(BaseBackendMsg):
    data: List[BaseBackendMsg]


@dataclass
class ExitMsg(BaseBackendMsg):
    pass


@dataclass
class UserMsg(BaseBackendMsg):
    uid: int
    input_ids: torch.Tensor  # CPU 一维 tensor
    sampling_params: SamplingParams


@dataclass
class AbortBackendMsg(BaseBackendMsg):
    uid: int


__all__ = [
    "BaseBackendMsg",
    "BatchBackendMsg",
    "ExitMsg",
    "UserMsg",
    "AbortBackendMsg",
]
