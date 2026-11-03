"""Prefill 调度：等待队列 + token budget + chunked prefill（M4）。

M3 的规则是"一条请求要么整段 prefill，要么不动"。M4 加入 chunk：

    长 prompt 被切成若干块，每块不超过 max_extend_tokens，
    跨多个 step 完成；只有最后一块算完才采样第一个 token。

为什么需要 chunk
================

1. **控制单步开销**：一次 prefill 的 token 数过多，会长时间占用 GPU，
   让已经在 decode 的请求等太久。
2. **降低峰值显存**：中间激活的大小和本步 token 数成正比。
3. **提高公平性**：短请求不必等长请求整段算完才能被调度。

代价
====

- 一条请求的 prefill 被拉长到多个 step，首 token 延迟变大；
- 中间块不能采样，必须等最后一块；
- attention 要处理"q 只是序列末尾一段"的情况
  （`TorchRefBackend` 的第三种 mask 分支）。

三种 Req
========

- `Req`：正常请求。prefill 完采样第一个 token，然后进入 decode。
- `ChunkedReq`：只 prefill 了一块、还没结束的请求。
  本步不采样、不追加 token，`can_decode` 恒为 False。
- decode 阶段的请求仍然是普通 `Req`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

import torch

from minisgl.core import Batch, Req

from .utils import PendingReq

if TYPE_CHECKING:
    from .table import TableManager


class ChunkedReq(Req):
    """一条还没 prefill 完的请求（只代表当前这一块）。"""

    def append_host(self, next_token: torch.Tensor) -> None:
        del next_token  # 只是为了保持和父类相同的签名
        # 用一下防止类型检查警告

        # 中间块不产生 token；如果真的被调用，说明调度逻辑有 bug。
        # 不会有next，也不该被调用
        raise NotImplementedError("ChunkedReq 不应该被采样")

    @property
    def can_decode(self) -> bool:
        # 关键：避免 ChunkedReq 被 DecodeManager 收进 running 集合。
        return False


@dataclass
class PrefillAdder:
    """按 token budget 往一个 Batch 里加请求。

    每次 `try_add_one` 只处理队首的一条 pending：

    - 新请求：分配 table 行，从 cached_len=0 开始切；
    - 续块请求：复用原来的 table 行，从上次的 cached_len 继续切。

    返回 None 表示"这一轮加不下了"，调用方应停止。
    """

    token_budget: int
    table_manager: TableManager

    def try_add_one(self, pending: PendingReq) -> Req | None:
        if self.token_budget <= 0:
            return None

        # 这条请求已经 prefill 到哪了？
        # - 第一次：cached_len = 0；
        # - 续块：用上一块 ChunkedReq 的 cached_len（complete_one 已更新）。
        cached_len = pending.chunked_req.cached_len if pending.chunked_req else 0
        remain_len = pending.input_len - cached_len
        assert remain_len > 0, "pending 请求已经 prefill 完了，不应再被调度"

        # 续块复用旧的 table 行；新请求才需要分配。
        if pending.chunked_req is not None:
            table_idx = pending.chunked_req.table_idx
        else:
            if self.table_manager.available_size == 0:
                return None
            table_idx = self.table_manager.allocate()

        # 本块大小 = min(预算, 剩余 prompt)。
        chunk_size = min(self.token_budget, remain_len)
        self.token_budget -= chunk_size

        end = cached_len + chunk_size
        is_chunked = end < pending.input_len
        CLS = ChunkedReq if is_chunked else Req

        # input_ids 只保留到本块结束：
        #   device_len = len(input_ids) = end
        #   extend_len = end - cached_len = chunk_size
        return CLS(
            input_ids=pending.input_ids[:end],
            table_idx=table_idx,
            cached_len=cached_len,
            output_len=pending.output_len,
            uid=pending.uid,
            sampling_params=pending.sampling_params,
        )


@dataclass
class PrefillManager:
    table_manager: TableManager
    pending_list: List[PendingReq] = field(default_factory=list)

    def add_one_req(self, pending_req: PendingReq) -> None:
        """把新请求放进等待队列。"""
        self.pending_list.append(pending_req)

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0

    def schedule_next_batch(self, token_budget: int) -> Batch | None:
        """从等待队列里凑一个 prefill Batch。

        只有队首连续的一段能被调度；遇到加不下的就停，
        保证 FIFO 顺序，不会让后面的请求插队。
        """
        if not self.pending_list:
            return None

        adder = PrefillAdder(token_budget, self.table_manager)
        reqs: List[Req] = []
        # 本步被切成 chunk 的 pending：下一轮还要继续，放在队首。
        chunked_list: List[PendingReq] = []
        processed = 0

        for pending in self.pending_list:
            req = adder.try_add_one(pending)#取出下一条要算的

            if req is None:#没预算了取不出来就停
                break

            processed += 1
            #记录处理了几条，更新完状态后拼接回去
            # 保证被处理的下一轮仍在队首

            if isinstance(req, ChunkedReq):
                pending.chunked_req = req #更新状态
                chunked_list.append(pending)#本轮被切分的pending序列
            else:
                # 整条 prompt 已经 prefill 完，下一轮从 pending 里移除。
                pending.chunked_req = None #不再加入
            reqs.append(req)#本轮要处理的真实批次

        if not reqs:
            return None

        # 前 processed 条：整条完成的已经丢弃，chunked 的留在队首；
        # 后面的 pending 原样保留。---拼接回序列，更新了状态
        self.pending_list = chunked_list + self.pending_list[processed:]
        
        return Batch(reqs=reqs, phase="prefill")#返回reqs---batch


__all__ = ["ChunkedReq", "PrefillAdder", "PrefillManager"]
