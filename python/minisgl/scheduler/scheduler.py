"""调度器：等待队列 + 运行队列 + chunked prefill（M4）。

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
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

import torch

from minisgl.core import Batch, SamplingParams

from .cache import CacheManager
from .config import SchedulerConfig
from .decode import DecodeManager
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager
from .utils import PendingReq

if TYPE_CHECKING:
    from minisgl.engine import Engine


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
        return self.prefill_manager.runnable or self.decode_manager.runnable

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

    def prepare_batch(self, batch: Batch) -> None:
        """把 Req 状态翻译成本步的扁平张量。

        对每条请求，本步要算的 token 永远是：

            input_ids[cached_len : device_len]

        - 完整 prefill：cached_len=0，整段 prompt；
        - chunked prefill：cached_len>0，只算一块；
        - decode：cached_len=device_len-1，只有最后 1 个 token。

        所以三种情况可以共用同一段代码。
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
            # RoPE 位置：必须是全局位置，chunked prefill 也同理
            positions.append(torch.arange(start, end, dtype=torch.long))
            # 这些 token 的 K/V 要写到池子的哪些线性位置
            out_loc.append(page_table[req.table_idx, start:end])

        batch.input_ids = torch.cat(input_ids).to(device=device, dtype=torch.long)
        batch.positions = torch.cat(positions).to(device)
        # out_loc 本来就在 device 上，保持 int32，store_kv 会自己转 long。
        batch.out_loc = torch.cat(out_loc).to(device)

        # padded_reqs 已由 Batch.__post_init__ 或 GraphRunner.pad_batch 设置。

        # attention backend 根据 batch 的形状生成 metadata。
        self.engine.ctx.attn_backend.prepare_metadata(batch)

    # ------------------------------------------------------------------
    # 执行一步
    # ------------------------------------------------------------------
    def run_step(self) -> List[Tuple[int, int, bool]] | None:
        """跑一个 step，返回 [(uid, next_token, finished), ...]。

        返回 None 表示"没有可跑的 batch"。
        返回空列表表示"跑了 batch，但本步全是 ChunkedReq，没有新 token"。
        """
        batch = self.schedule_next_batch()
        if batch is None:
            return None

        # CUDA graph 需要把 batch 补到固定大小；图关闭时 padded_reqs=reqs。
        self.engine.graph_runner.pad_batch(batch)

        # 先给本步的新 token 分配 KV 页，并把页地址写进 page_table；
        # prepare_batch 之后才能从 page_table 切出 out_loc。
        self.cache_manager.allocate_paged(batch.reqs)

        self.prepare_batch(batch)
        sample_args = self.engine.sampler.prepare(batch)

        with torch.inference_mode():
            output = self.engine.forward_batch(batch, sample_args)

        # 先让 decode manager 看到本步的请求：
        # 刚 prefill 完、还能继续生成的新请求会在这里加入 running。
        self.decode_manager.filter_reqs(batch.reqs)

        results: List[Tuple[int, int, bool]] = []
        next_tokens = output.next_tokens_cpu.tolist()

        for req, token in zip(batch.reqs, next_tokens):
            # ChunkedReq 本步只是 prefill 一块：
            # engine 虽然也采样了一个 token，但那是中间位置的结果，必须丢弃。
            if isinstance(req, ChunkedReq):
                continue

            token = int(token)
            req.append_host(torch.tensor([token], dtype=torch.long))

            finished = not req.can_decode
            if (
                not req.sampling_params.ignore_eos
                and self.config.eos_token_id is not None
            ):
                finished = finished or token == self.config.eos_token_id

            if finished:
                # EOS 提前结束时，请求可能"长度还没用完"，
                # 所以必须显式从 running 集合里移除。
                self.decode_manager.remove_req(req)
                # 把最后一段计算过的前缀插入缓存，并归还尾部页。
                self.cache_manager.cache_req(req, finished=True)
                self.table_manager.free(req.table_idx)
            elif batch.is_prefill:
                # prefill 刚结束：把 prompt 前缀插入缓存，
                # 这样后续共享同一前缀的请求可以直接命中。
                self.cache_manager.cache_req(req, finished=False)
            # 逻辑PD复用，只在于req新长度的大小

            results.append((req.uid, token, finished))

        return results

    def run(self, max_steps: int = 10000) -> Dict[int, List[int]]:
        """一直跑到所有请求结束，返回 uid -> 生成的 token 列表。"""
        outputs: Dict[int, List[int]] = {}

        for _ in range(max_steps):
            if not self.runnable:
                break

            step = self.run_step()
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
