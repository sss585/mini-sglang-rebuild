"""调度器：等待/运行队列、chunked prefill 和 overlap 流水线（M8）。

一个 step 的完整流程
====================

    1. schedule_next_batch()
         prefill 优先（或按配置 decode 优先）：
         - PrefillManager 从等待队列凑一个 prefill Batch；
         - 没有可 prefill 的，再让 DecodeManager 凑 decode Batch。

    2. prepare_batch(batch)
         填 input_ids / positions / out_loc；
         调 attention backend 生成 metadata。

    3. engine.forward_batch(batch, sampler.prepare(batch))
         forward -> complete_one -> 采样。

    4. 处理采样结果
         - 普通 Req：追加 token，判定 finished；
         - ChunkedReq：本步只是 prefill 一块，不采样、不追加；
         - 结束的请求归还 table 行；
         - 新 prefill 完的请求加入 decode 运行集合。

M4 的关键变化：prefill 可以分块。`ChunkedReq` 只代表当前这一块，
它的 `can_decode` 恒为 False，所以不会被误加入 decode 队列。

M8 将第 3、4 步拆成“提交”和“收尾”：normal_loop 立刻等本批结果，
overlap_loop 先提交下一批再处理上一批结果。GPU token_pool 提供下一步输入，
in-flight 计数保证 EOS 多算一步时，KV 页和 table 行不会被提前或重复释放。
run_step 保留同步接口；run 和服务 worker 才选择主循环。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Tuple

import torch

from minisgl.core import Batch, Req, SamplingParams

from .cache import CacheManager
from .config import SchedulerConfig
from .decode import DecodeManager
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager
from .utils import PendingReq

if TYPE_CHECKING:
    from minisgl.engine import Engine, ForwardOutput


@dataclass
class _InflightBatch:
    """已经提交给 GPU、但还没处理结果的 batch。"""

    batch: Batch
    output: ForwardOutput
    # 提交时（engine complete_one 之后）就确定“长度用完”的请求
    finish_by_length: List[bool]


class Scheduler:
    """单进程调度器：管理等待队列和运行队列。"""

    def __init__(
        self,
        engine: Engine,
        config: SchedulerConfig | None = None,
        *,
        max_extend_tokens: int | None = None,
        eos_token_id: int | None = None,
        decode_first: bool | None = None,
        cache_type: str | None = None,
    ) -> None:
        self.engine = engine

        # 兼容 M3 的调用方式：Scheduler(engine, eos_token_id=...)。
        # 新代码建议直接传 SchedulerConfig。
        if config is None:
            config = SchedulerConfig(
                max_extend_tokens=(
                    8192 if max_extend_tokens is None else max_extend_tokens
                ),
                eos_token_id=eos_token_id,
                decode_first=(
                    False if decode_first is None else decode_first
                ),
                cache_type=(
                    "radix" if cache_type is None else cache_type
                ),
            )
        else:
            assert max_extend_tokens is None, "config 和 max_extend_tokens 只能传一个"
            assert eos_token_id is None, "config 和 eos_token_id 只能传一个"
            assert decode_first is None, "config 和 decode_first 只能传一个"
            assert cache_type is None, "config 和 cache_type 只能传一个"
            # 接口兼容

        self.config = config

        self.table_manager = TableManager(
            engine.max_running_req, engine.page_table
        )
        self.decode_manager = DecodeManager(engine.page_size)
        self.cache_manager = CacheManager(
            num_pages=engine.num_pages,
            page_size=engine.page_size,
            page_table=engine.page_table,
            cache_type=config.cache_type,
        )
        self.prefill_manager = PrefillManager(
            self.cache_manager,
            self.table_manager,
            self.decode_manager,
        )

        self._next_uid = 0

        # overlap scheduling 状态
        self.token_pool = self.table_manager.token_pool
        self._pending: _InflightBatch | None = None
        # 已提交、还没处理结果的 batch 数（每个 Req 一份计数）
        self._inflight: Dict[Req, int] = {}
        # 已经判定 finished、但还有 in-flight batch 没排空的请求
        self._finished_reqs: set[Req] = set()
        self.overlap_enabled = (
            os.environ.get("MINISGL_DISABLE_OVERLAP_SCHEDULING", "0") != "1"
            and engine.device.type == "cuda"
        )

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
        assert input_ids.numel() > 0, "prompt 不能为空"

        if uid is None:
            uid = self._next_uid
            self._next_uid += 1

        self.prefill_manager.add_one_req(
            PendingReq(
                uid=uid,
                input_ids=input_ids,
                sampling_params=sampling_params or SamplingParams(),
            )
        )
        return uid

    @property
    def runnable(self) -> bool:
        return (
            self.prefill_manager.runnable
            or self.decode_manager.runnable
            or self._pending is not None
        )

    # ------------------------------------------------------------------
    # 调度
    # ------------------------------------------------------------------
    def schedule_next_batch(self) -> Batch | None:
        """选下一批要计算的请求。

        默认策略（decode_first=False）：
            prefill 优先；没有可 prefill 的才 decode。

        decode_first=True：
            running 请求优先 decode，适合"首 token 延迟不重要、
            已开始的请求要持续出 token"的场景；代价是 prefill 可能被推迟。

        默认策略下 decode 会不会被饿死？
            chunked prefill 把长 prompt 切成有限块，每块受
            max_extend_tokens 限制，所以 decode 最多等
            “长 prompt 的块数” 个 step，不是无限等待。
        """
        if self.config.decode_first and self.decode_manager.runnable:
            batch = self.decode_manager.schedule_next_batch()
            if batch is not None:
                return batch

        batch = self.prefill_manager.schedule_next_batch(
            self.config.max_extend_tokens
        )
        if batch is not None:
            return batch

        return self.decode_manager.schedule_next_batch()#兜底

    def prepare_batch(
        self,
        batch: Batch,
        wait_event: torch.cuda.Event | None = None,
    ) -> None:
        """把 Req 状态翻译成本步的扁平张量。

        输入 token 来自 GPU 上的 `token_pool`，而不是 CPU `req.input_ids`：

        - prefill / chunked：本步的 prompt token 从 CPU 拷进 token_pool；
        - decode：token_pool 里已经有上一步采样出的 token。

        这样调度下一批时不需要等 CPU 侧把 token append 到 `req.input_ids`。
        """
        device = self.engine.device
        page_table = self.engine.page_table
        token_pool = self.token_pool

        # 上一步的 token_pool 写入在 engine stream 上；
        # 父 stream 先等它，后面的 gather 才读得到新 token。
        if wait_event is not None and device.type == "cuda":
            torch.cuda.current_stream(device).wait_event(wait_event)

        input_ids: List[torch.Tensor] = []
        positions: List[torch.Tensor] = []
        out_loc: List[torch.Tensor] = []

        for req in batch.reqs:
            start, end = req.cached_len, req.device_len
            assert end <= page_table.size(1), (
                f"序列长度 {end} 超过 page_table 上限 {page_table.size(1)}"
            )

            # prefill 的 token 来自 CPU prompt；decode 的已经在 token_pool 里
            if batch.is_prefill:
                token_pool[req.table_idx, start:end] = req.input_ids[
                    start:end
                ].to(device=device, dtype=torch.int32)
                #cpu只调度位置，具体数值在token pool里面，只把新的放进去

            # 本步真正要计算的 token（GPU 侧）
            input_ids.append(token_pool[req.table_idx, start:end])
            # RoPE 位置：必须是全局位置，chunked prefill 也同理
            positions.append(torch.arange(start, end, dtype=torch.long))
            # 这些 token 的 K/V 要写到池子的哪些线性位置
            out_loc.append(page_table[req.table_idx, start:end])

        batch.input_ids = torch.cat(input_ids).to(
            device=device, dtype=torch.long
        )
        batch.positions = torch.cat(positions).to(device)
        # out_loc 本来就在 device 上，保持 int32，store_kv 会自己转 long。
        batch.out_loc = torch.cat(out_loc).to(device)

        # padded_reqs 已由 Batch.__post_init__ 或 GraphRunner.pad_batch 设置。

        # attention backend 根据 batch 的形状生成 metadata。
        self.engine.ctx.attn_backend.prepare_metadata(batch)

    # ------------------------------------------------------------------
    # 执行一步
    # ------------------------------------------------------------------
    def _make_out_slots(self, batch: Batch) -> torch.Tensor:
        """计算本步采样出的 token 要写到 token_pool 的哪些位置。

        `req.device_len`（complete_one 之前）就是“下一个 token”的下标：

        - prefill：prompt 长度 L -> 第一个新 token 存在 token_pool[L]
        - decode ：当前长度 E -> 新 token 存在 token_pool[E]

        ChunkedReq 不产生 token，写到 dummy 行。
        """
        max_seq = self.token_pool.size(1)
        dummy = self.engine.max_running_req * max_seq
        slots: List[int] = []

        for req in batch.reqs:
            if isinstance(req, ChunkedReq):
                slots.append(dummy)
                continue
            pos = req.device_len
            if pos >= max_seq:
                slots.append(dummy)
            else:
                slots.append(req.table_idx * max_seq + pos)

        return torch.tensor(
            slots, dtype=torch.long, device=self.token_pool.device
        )#计算并写入对应位置坐标

    def _schedule_and_submit(
        self,
        wait_event: torch.cuda.Event | None = None,
    ) -> _InflightBatch | None:
        """调度一批 -> 准备输入 -> 异步提交给 GPU。"""
        batch = self.schedule_next_batch()
        if batch is None:
            return None

        # CUDA graph 需要把 batch 补到固定大小；图关闭时 padded_reqs=reqs。
        self.engine.graph_runner.pad_batch(batch)

        # 给本步的新 token 分配 KV 页，并写 page_table。
        self.cache_manager.allocate_paged(batch.reqs)

        self.prepare_batch(batch, wait_event=wait_event)
        sample_args = self.engine.sampler.prepare(batch)
        out_slots = self._make_out_slots(batch)

        with torch.inference_mode():
            output = self.engine.forward_batch_async(
                batch,
                sample_args,
                token_pool=self.token_pool,
                out_slots=out_slots,
                wait_event=wait_event,
            )

        # engine 已经 complete_one；此时 can_decode 反映“本步生成完”的状态。
        finish_by_length = [
            False if isinstance(req, ChunkedReq) else (not req.can_decode)
            for req in batch.reqs
        ]

        # 刚 prefill 完的请求加入 running；长度用完的移出。
        # 注意：EOS 要等结果回来才知道，可能多算一步，后面用 finished_reqs 兜底。
        self.decode_manager.filter_reqs(batch.reqs)

        for req in batch.reqs:
            if not isinstance(req, ChunkedReq):
                self._inflight[req] = self._inflight.get(req, 0) + 1
                #由于cpu一直提交，这里记录落后几步

        return _InflightBatch(batch, output, finish_by_length)#提交pending

    def _finalize_req(self, req: Req) -> None:
        """真正释放一条已结束请求的资源，保证只释放一次。"""
        # 调用各种结束函数
        # 用当前的 cached_len 插入缓存；如果是被“多算”的请求，
        # input_ids 可能比 cached_len 短，cache 内部会按实际长度截断，
        # 多出来的页会作为 tail 被释放。
        self.cache_manager.cache_req(req, finished=True)
        self.table_manager.free(req.table_idx)
        self._finished_reqs.discard(req)
        self._inflight.pop(req, None)

    def _process_inflight(
        self,
        inflight: _InflightBatch,
    ) -> List[Tuple[int, int, bool]]:
        """等 GPU 结果，更新请求状态并返回本批的 token。"""
        # 收尾先前发出的请求，更新结果状态
        output = inflight.output
        if output.copy_done_event is not None:
            output.copy_done_event.synchronize()
            # 结果已经完全写回cpu后触发---保证同步

        batch = inflight.batch
        next_tokens = output.next_tokens_cpu.tolist()
        results: List[Tuple[int, int, bool]] = []

        for req, token, finished_by_len in zip(
            batch.reqs, next_tokens, inflight.finish_by_length
        ):
            if isinstance(req, ChunkedReq):
                # 中间块不采样、不追加---chunk分块
                continue

            remaining = self._inflight.get(req, 1) - 1
            # 提前cpu预构建，导致可能提交了往后数个长度大小
            if remaining <= 0:
                self._inflight.pop(req, None)
            else:
                self._inflight[req] = remaining

            if req in self._finished_reqs:
                # 这条请求在更早的 batch 已经结束；本步是为它“多算”的一步。
                # token 丢弃；等所有 in-flight batch 排空后统一释放资源。
                if remaining == 0:
                    self._finalize_req(req)
                continue

            token = int(token)
            req.append_host(torch.tensor([token], dtype=torch.long))

            eos_finished = (
                not req.sampling_params.ignore_eos
                and self.config.eos_token_id is not None
                and token == self.config.eos_token_id
            )
            finished = bool(finished_by_len or eos_finished)

            if finished:
                self.decode_manager.remove_req(req)
                self._finished_reqs.add(req)
                # 如果还有已经提交的 batch 包含它，等那些 batch 处理完再释放，
                # 避免 table 行/页被重复 free。
                if remaining == 0:
                    self._finalize_req(req)#都结束了
            elif batch.is_prefill and not self.overlap_enabled:
                # 非 overlap 模式：prefill 结束后立刻把前缀插入缓存。
                #
                # overlap 模式下先不插：下一批可能已经在 GPU 上使用这条请求的
                # page_table；此时插入前缀可能释放/改写仍被 in-flight batch
                # 使用的页，造成 use-after-free。等请求结束、in-flight 排空后
                # 在 _finalize_req 里统一插入。

                # ！！！区别只在于prefill结束后的那个时刻，正常的入一次树，overlap不入

                # kv池是自动插入，这里知道是插入radix树，合并替换插入，等结束后再登记上树
                # 树中共用页有锁保护，但这里是请求的私用页，加入树的时候可能会因为已经存在导致被释放
                # 进而导致已经提交的下一步操作出错，故此处等到请求结束后再加入树
                self.cache_manager.cache_req(req, finished=False)

            results.append((req.uid, token, finished))

        return results

    def normal_loop(self) -> List[Tuple[int, int, bool]] | None:
        """同步路径：提交后立刻等结果（对照 baseline）。"""
        inflight = self._schedule_and_submit()
        if inflight is None:
            return None
        return self._process_inflight(inflight)

    def overlap_loop(self) -> List[Tuple[int, int, bool]] | None:
        """重叠路径：GPU 算本批时，CPU 调度下一批并处理上一批结果。（处于中间调度）"""
        if self._pending is None: #上一轮已经提交给gpu的批次---pending等待时期
            inflight = self._schedule_and_submit()
            if inflight is None:
                return None
            # 本步只是提交，还没有 token；下一次 run_step 再处理结果
            self._pending = inflight
            return []

        prev = self._pending
        self._pending = None

        # 先提交下一批：它和 prev 在同一个 engine stream 上排队，
        # GPU 跑 prev 时，CPU 完成调度/准备；下一批随后执行。
        next_inflight = self._schedule_and_submit(
            wait_event=prev.output.copy_done_event
        )

        # prev 的结果现在已经可以读了；这一步的 CPU 处理和下一批 GPU 重叠。
        results = self._process_inflight(prev)#提交后等本批
        self._pending = next_inflight
        return results
    # inflight 还有cpu未处理的，可能是0，1，2，姑且计数，无深流水线

    def run_step(self) -> List[Tuple[int, int, bool]] | None:
        """跑一个 step，返回 [(uid, next_token, finished), ...]。

        返回 None 表示"没有可跑的 batch"。
        返回空列表表示"只推进了 chunked prefill，本步没有新 token"。

        保留 M3–M7 的同步单步接口；批量 run() 和服务 worker
        才使用下面两种主循环。调用者不能在流水线有待处理结果时混用。
        """
        assert self._pending is None, "先排空 overlap_loop，再调用 run_step"
        return self.normal_loop()

    def run(self, max_steps: int = 10000) -> Dict[int, List[int]]:
        """一直跑到所有请求结束，返回 uid -> 生成的 token 列表。"""
        outputs: Dict[int, List[int]] = {}

        for _ in range(max_steps):
            if not self.runnable:
                break

            step = (
                self.overlap_loop() if self.overlap_enabled else self.normal_loop()
            )
            if step is None:
                raise RuntimeError(
                    "调度卡住：有等待请求但没有可用的 table 行 / 预算"
                )

            # step 可能为空（本步只推进了 chunked prefill），
            # 这是正常进展，继续下一轮。
            for uid, token, _ in step:
                outputs.setdefault(uid, []).append(token)
        else:
            raise RuntimeError(f"超过 max_steps={max_steps} 仍未完成")

        return outputs


__all__ = ["Scheduler"]
