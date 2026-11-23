"""tokenizer / detokenizer 进程的消息（M7）。

    frontend  --TokenizeMsg-->  tokenizer
    tokenizer --UserMsg-->      scheduler

    scheduler --DetokenizeMsg--> detokenizer
    detokenizer --UserReply-->    frontend
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from minisgl.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseTokenizerMsg:
    @staticmethod
    def encoder(msg: BaseTokenizerMsg) -> Dict[str, Any]:
        return serialize_type(msg)

    @staticmethod
    def decoder(data: Dict[str, Any]) -> BaseTokenizerMsg:
        return deserialize_type(globals(), data)


@dataclass
class BatchTokenizerMsg(BaseTokenizerMsg):
    data: List[BaseTokenizerMsg]


@dataclass
class DetokenizeMsg(BaseTokenizerMsg):
    uid: int
    next_token: int
    finished: bool


@dataclass
class TokenizeMsg(BaseTokenizerMsg):
    uid: int
    text: str | List[Dict[str, str]]
    sampling_params: SamplingParams


@dataclass
class AbortMsg(BaseTokenizerMsg):
    uid: int


@dataclass
class ExitTokenizerMsg(BaseTokenizerMsg):
    """通知 detokenizer 进程退出。"""


__all__ = [
    "BaseTokenizerMsg",
    "BatchTokenizerMsg",
    "DetokenizeMsg",
    "TokenizeMsg",
    "AbortMsg",
    "ExitTokenizerMsg",
]
