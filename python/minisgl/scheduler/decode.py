"""Decode 调度（M3 最小版）。

进入 decode 的请求有一个共同点：本步只需要算 1 个 token，
所以可以把所有请求拼成一个 Batch，一次 forward 全部算完。

    q_len = 1 / 请求，kv_len = 各自的 device_len

这也是 decode 能"连续批处理"的基础：每条请求的序列长度可以不同，
attention 按各自长度 gather，不需要 padding 到同样长。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Set

from minisgl.core import Batch, Req


@dataclass
class DecodeManager:
    page_size: int
    running_reqs: Set[Req] = field(default_factory=set)

    def filter_reqs(self, reqs: Iterable[Req]) -> None:
        """把新请求并进运行集合，并丢掉已经不能再 decode 的。

        `Req.__hash__` 默认按对象身份，所以同一个 Req 放进 set 不会重复。
        """
        self.running_reqs = {
            req for req in self.running_reqs.union(reqs) if req.can_decode
        }#取大并集看可用的

    def remove_req(self, req: Req) -> None:
        """请求结束（长度用完或命中 EOS）时移出运行集合。"""
        self.running_reqs.discard(req)#discard抛弃

    @property
    def runnable(self) -> bool:
        return len(self.running_reqs) > 0

    @property
    def inflight_tokens(self) -> int:
        """运行中请求未来还会占用的 token 数（M4 预留给 prefill 预算）。"""
        tokens_reserved = (self.page_size - 1) * len(self.running_reqs)#请求数
        return sum(req.remain_len for req in self.running_reqs) + tokens_reserved
    # 最大可以生成token数+页内浪费（max-1 * len）

    def schedule_next_batch(self) -> Batch | None:
        """所有 running 请求拼成一个 decode Batch。

        按 uid 排序只是为了输出顺序稳定，不影响正确性。
        """
        if not self.runnable:
            return None
        return Batch(
            reqs=sorted(self.running_reqs, key=lambda req: req.uid),
            phase="decode",
        )


__all__ = ["DecodeManager"]
