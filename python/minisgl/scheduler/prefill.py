"""Prefill 调度（M3 最小版）。

prefill 阶段一次把请求的整段 prompt 算完，并采样出第一个新 token。

M3 的规则：

1. 按到达顺序（FIFO）取等待队列里的请求；
2. 每条请求分配一个 page_table 行号；
3. 受 token_budget 限制：装不下就留到下一轮；
4. 不做 chunk：一条请求要么整段算，要么不动。

第 4 点是 M3 和 M4 的分界线。M4 会把超长 prompt 切成多个 chunk，
并引入 `ChunkedReq`（chunk 中间不采样、不追加 token）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

from minisgl.core import Batch, Req

from .utils import PendingReq

if TYPE_CHECKING:
    from .table import TableManager


@dataclass
class PrefillManager:
    table_manager: TableManager
    pending_list: List[PendingReq] = field(default_factory=list)
                                    #默认工厂，无值时生成一个list 
    def add_one_req(self, pending_req: PendingReq) -> None:
        """把新请求放进等待队列。"""
        self.pending_list.append(pending_req)

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0

    def schedule_next_batch(self, token_budget: int) -> Batch | None:
        """从等待队列里凑一个 prefill Batch。

        返回 None 表示这轮没有可 prefill 的请求（队列空或没行号）。
        """
        if not self.pending_list or self.table_manager.available_size == 0:
            return None

        reqs: List[Req] = []
        budget = token_budget

        while self.pending_list:
            pending = self.pending_list[0]

            # M3 不切 chunk：
            # - 第一条请求即使超过 budget 也要收下，否则调度会卡死；
            # - 后面的请求装不下就留给下一轮。
            if reqs and pending.input_len > budget:
                break

            if self.table_manager.available_size == 0:
                # table---管理batch的每行
                break

            self.pending_list.pop(0)
            table_idx = self.table_manager.allocate()
            # 从可用列表里退一个出来

            # 分配行号之后，PendingReq 才变成真正参与计算的 Req。
            # cached_len=0：整段 prompt 都还没算过。
            req = Req(
                input_ids=pending.input_ids,
                table_idx=table_idx,
                cached_len=0,
                output_len=pending.output_len,
                uid=pending.uid,#给每个请求区分的id
                sampling_params=pending.sampling_params,  # 该请求的采样参数
            )
            reqs.append(req)
            budget -= pending.input_len

        if not reqs:
            return None
        return Batch(reqs=reqs, phase="prefill")


__all__ = ["PrefillManager"]
