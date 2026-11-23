"""前端（API server）消息（M7）。

detokenizer 处理完后，把增量文本回给前端：

    UserReply(uid, incremental_output, finished)

流式接口每次返回一小段增量文本；非流式接口可以攒到 finished 再返回。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from .utils import deserialize_type, serialize_type


@dataclass
class BaseFrontendMsg:
    @staticmethod
    def encoder(msg: BaseFrontendMsg) -> Dict[str, Any]:
        return serialize_type(msg)

    @staticmethod
    def decoder(data: Dict[str, Any]) -> BaseFrontendMsg:
        return deserialize_type(globals(), data)


@dataclass
class BatchFrontendMsg(BaseFrontendMsg):
    data: List[BaseFrontendMsg]


@dataclass
class UserReply(BaseFrontendMsg):
    uid: int
    incremental_output: str
    finished: bool


__all__ = ["BaseFrontendMsg", "BatchFrontendMsg", "UserReply"]
