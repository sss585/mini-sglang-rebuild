"""最小调度器（M3）：把请求组织成 prefill / decode Batch。

一个 step 的完整流程
====================

    1. schedule_next_batch()
         有 pending 请求 -> prefill（优先）
         否则 running 请求 -> decode

    2. prepare_batch(batch)
         填 input_ids / positions / out_loc；
         调 attention backend 生成 metadata。

    3. engine.forward_batch(batch, sampler.prepare(batch))
         forward -> complete_one -> 采样。

    4. 处理采样结果
         把新 token 追加到请求；
         判定 finished（长度用完 / 命中 EOS）；
         结束的请求归还 table 行；
         新 prefill 的请求加入 decode 运行集合。

M3 是"同步、单步"版本：没有 chunked prefill、没有 Radix 前缀复用、
没有重叠调度。M4 会把这里扩成连续批处理的主循环。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

import torch

from minisgl.core import Batch, SamplingParams

from .decode import DecodeManager
from .prefill import PrefillManager
from .table import TableManager
from .utils import PendingReq

if TYPE_CHECKING:
    from minisgl.engine import Engine


class Scheduler:
    """单进程调度器：管理等待队列和运行队列。"""

    def __init__(
        self,
        engine: Engine,
        *,
        max_extend_tokens: int = 8192,
        eos_token_id: int | None = None,
    ) -> None:
        self.engine = engine
        self.max_extend_tokens = max_extend_tokens
        self.eos_token_id = eos_token_id

        self.table_manager = TableManager(#管理表
            engine.max_running_req, engine.page_table
        )
        self.prefill_manager = PrefillManager(self.table_manager)
        self.decode_manager = DecodeManager(engine.page_size)

        self._next_uid = 0

    # ------------------------------------------------------------------
    # 请求入口
    # ------------------------------------------------------------------
    def add_request(
        self,
        input_ids: torch.Tensor,
        sampling_params: SamplingParams | None = None,
        *,
        uid: int | None = None,
    ) -> int:
        """加入一条新请求，返回它的 uid。"""
        input_ids = input_ids.detach().cpu().view(-1)
        # detach---设为不需要维护梯度，view把张量展开，
        # 去掉可能多余的batch维，改成一维
        assert input_ids.numel() > 0, "prompt 不能为空"

        if uid is None:
            uid = self._next_uid
            self._next_uid += 1

        self.prefill_manager.add_one_req(
            PendingReq(#新请求---先p
                uid=uid,
                input_ids=input_ids,
                sampling_params=sampling_params or SamplingParams(),
            )
        )
        return uid

    @property
    def runnable(self) -> bool:#有东西在跑
        return self.prefill_manager.runnable or self.decode_manager.runnable

    # ------------------------------------------------------------------
    # 调度
    # ------------------------------------------------------------------
    def schedule_next_batch(self) -> Batch | None:
        """prefill 优先；没有可 prefill 的再做 decode。"""
        batch = self.prefill_manager.schedule_next_batch(
            self.max_extend_tokens
        )
        if batch is None:
            batch = self.decode_manager.schedule_next_batch()
        return batch   #饥饿，等死了

    def prepare_batch(self, batch: Batch) -> None:
        """把 Req 状态翻译成本步的扁平张量。

        对每条请求，本步要算的 token 永远是：

            input_ids[cached_len : device_len]

        - prefill：cached_len=0，整段 prompt；
        - decode ：cached_len=device_len-1，只有最后 1 个 token。

        所以 prefill 和 decode 可以共用同一段代码。
        """
        device = self.engine.device
        page_table = self.engine.page_table

        input_ids: List[torch.Tensor] = []
        positions: List[torch.Tensor] = []
        out_loc: List[torch.Tensor] = []

        for req in batch.reqs:
            start, end = req.cached_len, req.device_len
            assert end <= page_table.size(1), (
                f"序列长度 {end} 超过 page_table 上限 {page_table.size(1)}"
            )

            # 本步真正要计算的 token
            input_ids.append(req.input_ids[start:end])
            # RoPE 位置：prefill 是 0..L-1，decode 是 pos
            positions.append(torch.arange(start, end, dtype=torch.long))
                         # 截取这几个位置出来----arange
            # 这些 token 的 K/V 要写到池子的哪些线性位置
            out_loc.append(page_table[req.table_idx, start:end])
            # 还是静态，提前分配好内存了

        # torch.cat = concatenate，把多个张量沿已有的某一维拼接起来。默认0维度
        # 此处把序列拼接成一维长条
        batch.input_ids = torch.cat(input_ids).to(device=device, dtype=torch.long)
        batch.positions = torch.cat(positions).to(device)
        # out_loc 本来就在 device 上，保持 int32，store_kv 会自己转 long。
        batch.out_loc = torch.cat(out_loc).to(device)

        # M3 没有 CUDA graph，padded 和真实请求相同。
        batch.padded_reqs = batch.reqs

        # attention backend 根据 batch 的形状生成 metadata。
        self.engine.ctx.attn_backend.prepare_metadata(batch)

    # ------------------------------------------------------------------
    # 执行一步
    # ------------------------------------------------------------------
    def run_step(self) -> List[Tuple[int, int, bool]]:
        """跑一个 step，返回 [(uid, next_token, finished), ...]。

        没有可跑的 batch 时返回空列表。
        """
        batch = self.schedule_next_batch()
        if batch is None:
            return []

        self.prepare_batch(batch)
        sample_args = self.engine.sampler.prepare(batch)

        with torch.inference_mode():#推理状态，不记录梯度
            output = self.engine.forward_batch(batch, sample_args)

        # 先让 decode manager 看到本步的请求：
        # 刚 prefill 完、还能继续生成的新请求会在这里加入 running。
        self.decode_manager.filter_reqs(batch.reqs)

        results: List[Tuple[int, int, bool]] = []
        next_tokens = output.next_tokens_cpu.tolist()

        for req, token in zip(batch.reqs, next_tokens):
            token = int(token)
            req.append_host(torch.tensor([token], dtype=torch.long))

            finished = not req.can_decode
            if not req.sampling_params.ignore_eos and self.eos_token_id is not None:
                finished = finished or token == self.eos_token_id
                # 有设置结束字符，然后判断是否到最后了

            if finished:
                # EOS 提前结束时，请求可能"长度还没用完"，
                # 所以必须显式从 running 集合里移除。
                self.decode_manager.remove_req(req)
                self.table_manager.free(req.table_idx)

            results.append((req.uid, token, finished))

        return results

    def run(self, max_steps: int = 10000) -> Dict[int, List[int]]:
        """一直跑到所有请求结束，返回 uid -> 生成的 token 列表。"""
        outputs: Dict[int, List[int]] = {}

        for _ in range(max_steps):
            if not self.runnable:
                break

            step = self.run_step()
            if not step:
                raise RuntimeError(
                    "调度卡住：有等待请求但没有可用的 table 行 / 预算"
                )

            for uid, token, _finished in step:
                outputs.setdefault(uid, []).append(token)
                # setdefault(uid, []) 有就插入，没有就默认[]
        else:
            raise RuntimeError(f"超过 max_steps={max_steps} 仍未完成")

        return outputs


__all__ = ["Scheduler"]
