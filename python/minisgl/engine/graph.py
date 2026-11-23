"""CUDA graph 基础设施（M6）。

CUDA graph 的思路
=================

decode 每步都是"固定 batch、每条请求 q_len=1"的 forward，
形状稳定，适合把整段 kernel 启动录成一张图：

    capture: 跑一遍 forward，把 GPU 操作录下来
    replay : 一次调用重放整张图，省掉几百次 CPU kernel launch

限制
====

1. 输入/输出地址必须固定 -> 用静态 buffer；
2. shape 必须固定 -> batch 按 [1,2,4,8,...] 分档，补 dummy 请求；
3. 不能有依赖数据的 Python 控制流。

当前实现状态
============

我们的 `TorchRefBackend` 是纯 PyTorch 参考实现：

- 按请求 Python 循环；
- 动态 shape / gather；
- 每个请求的 kv_len 不同。

这些在 replay 时不会重新执行 Python，也无法用固定 shape 表达变长 KV，
所以 torch_ref **不支持** CUDA graph 捕获。

这里先把架构搭好：

- `GraphRunner` 负责分档、padding、静态 buffer、capture/replay；
- attention 后端通过 `supports_cuda_graph` 声明自己能不能捕获；
- torch_ref 返回 False，GraphRunner 自动禁用；
- M10 接入 FlashInfer 后，把 `supports_cuda_graph` 设为 True，
  并实现 `init_capture_graph / prepare_for_capture / prepare_for_replay`，
  这套 GraphRunner 就能直接工作。
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List

import torch

from minisgl.core import Batch, get_global_ctx

if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend
    from minisgl.core import Req
    from minisgl.models import BaseLLMModel


def mem_GB(size: int) -> str:
    return f"{size / (1024**3):.2f} GiB"


def get_free_memory(device: torch.device) -> int:
    return torch.cuda.mem_get_info(device)[0]


@dataclass
class GraphCaptureBuffer:
    """capture / replay 时使用的固定地址 buffer。"""

    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def init(
        cls,
        bs: int,
        vocab_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> GraphCaptureBuffer:
        return cls(
            input_ids=torch.zeros(bs, dtype=torch.long, device=device),
            out_loc=torch.zeros(bs, dtype=torch.int32, device=device),
            positions=torch.zeros(bs, dtype=torch.long, device=device),
            logits=torch.empty(bs, vocab_size, dtype=dtype, device=device),
        )

    def set_batch(self, batch: Batch) -> None:
        """把 batch 的输入字段指向静态 buffer 的切片。"""
        # slice格式，取前n个，取视图
        _slice = slice(batch.padded_size)
        batch.input_ids = self.input_ids[_slice]
        batch.out_loc = self.out_loc[_slice]
        batch.positions = self.positions[_slice]

    def copy_from(self, batch: Batch) -> None:
        """replay 前把真实数据拷进静态 buffer。"""
        _slice = slice(batch.padded_size)
        self.input_ids[_slice] = batch.input_ids
        self.out_loc[_slice] = batch.out_loc
        self.positions[_slice] = batch.positions


def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> List[int]:
    """决定要捕获哪些 batch size。"""
    if cuda_graph_bs is not None:
        return sorted(set(cuda_graph_bs))

    free_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        # 8GB 卡不需要很大的 graph；大显存可以多录一些
        cuda_graph_max_bs = 256 if free_gb > 80 else 16

    if cuda_graph_max_bs < 1:
        return []

    candidates = [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
    #                                  start，end，              step
    return sorted({bs for bs in candidates if bs <= cuda_graph_max_bs})


class GraphRunner:
    """负责 CUDA graph 的捕获、padding 和回放。"""

    def __init__(
        self,
        *,
        stream: torch.cuda.Stream | None,
        device: torch.device,
        model: BaseLLMModel,
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: List[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        vocab_size: int,
        dummy_req: Req,
        dtype: torch.dtype,
    ) -> None:
        self.stream = stream
        self.device = device
        self.model = model
        self.attn_backend = attn_backend
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.dummy_req = dummy_req

        self.graph_map: Dict[int, torch.cuda.CUDAGraph] = {}
        self.buffer: GraphCaptureBuffer | None = None
        self.disabled_reason = ""

        # 后端声明自己是否支持 CUDA graph
        if not getattr(attn_backend, "supports_cuda_graph", False):
            # 同使用hasattr
            # 没有不报，而是返回false
            self.graph_bs_list: List[int] = []
            self.max_graph_bs = 0
            self.disabled_reason = (
                "attention backend does not support CUDA graph capture"
            )
            return

        bs_list = _determine_cuda_graph_bs(
            cuda_graph_bs, cuda_graph_max_bs, free_memory
        )#捕获list
        self.graph_bs_list = sorted(bs_list)
        self.max_graph_bs = max(self.graph_bs_list, default=0)
        if self.max_graph_bs > 0:
            self._capture_graphs()

    # ------------------------------------------------------------------
    # 捕获
    # ------------------------------------------------------------------
    def _capture_graphs(self) -> None:
        assert self.stream is not None
        self.attn_backend.init_capture_graph(
            max_seq_len=self.max_seq_len,
            bs_list=self.graph_bs_list,
        )
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        self.buffer = GraphCaptureBuffer.init(
            self.max_graph_bs,
            self.vocab_size,
            self.device,
            dtype=self.dtype,
        )

        pool = None
        # 从大到小捕获，方便复用 graph pool
        for bs in sorted(self.graph_bs_list, reverse=True):
            # 倒序，复用大显存块
            graph = torch.cuda.CUDAGraph()
            batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
            batch.padded_reqs = batch.reqs

            self.attn_backend.prepare_for_capture(batch)
            self.buffer.set_batch(batch)#使用的固定地址

            # 先 warmup 一次，再正式捕获
            with get_global_ctx().forward_batch(batch):
                self.buffer.logits[:bs] = self.model()#先正常跑一遍
                with torch.cuda.graph(#进入捕获流程
                    graph, pool=pool, stream=self.stream
                ):
                    self.buffer.logits[:bs] = self.model()#捕获

            if pool is None:
                pool = graph.pool()
            self.graph_map[bs] = graph#保存图

    # ------------------------------------------------------------------
    # 调度 / 回放
    # ------------------------------------------------------------------
    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return (
            batch.is_decode
            and len(self.graph_map) > 0
            and batch.size <= self.max_graph_bs
        )

    def pad_batch(self, batch: Batch) -> None:
        """把真实 batch 补到最近的 graph batch size。"""
        if self.can_use_cuda_graph(batch):
            padded_size = next(
                bs for bs in self.graph_bs_list if bs >= batch.size
            )#小-大，取出所有大的，然后next取第一个
            batch.padded_reqs = batch.reqs + [self.dummy_req] * (
                padded_size - batch.size
            )
        else:
            batch.padded_reqs = batch.reqs

    def replay(self, batch: Batch) -> torch.Tensor:
        assert self.can_use_cuda_graph(batch)
        assert self.buffer is not None

        self.buffer.copy_from(batch)
        #一个graph对应一个固定地址·，故每个batch本身就是串行，都要移到固定地址
        # 也可以多份图来并发
        # 动态长度作为变量，每次运行时固定位置读取
        # attention不记录，最后再用一张大图
        
        self.attn_backend.prepare_for_replay(batch)

        graph = self.graph_map[batch.padded_size]
        graph.replay()
        return self.buffer.logits[: batch.size]

    def destroy_cuda_graphs(self) -> None:
        del self.graph_map
        gc.collect()


__all__ = [
    "GraphRunner",
    "GraphCaptureBuffer",
    "get_free_memory",
    "mem_GB",
]
