"""Attention 后端的接口。

注意力后端负责：
1. 根据 batch 的形状准备 metadata（每条请求的 q/kv 长度、偏移等）；
2. 把本步新算出的 K/V 写入 KV cache；
3. 从 cache 读取历史 K/V，计算 attention。

M2 的实现是 torch_ref.py（纯 PyTorch）；以后可以换成 FlashInfer。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    import torch
    from minisgl.core import Batch


@dataclass
class BaseAttnMetadata(ABC):
    """一次 forward 的 attention 元数据。

    具体字段由后端自己决定；上层只依赖 get_last_indices()。
    """

    @abstractmethod
    def get_last_indices(self, bs: int) -> torch.Tensor:
        """返回每条请求最后一个 token 在扁平 q 里的下标，形状 [bs]。

        //batch压缩成以为，yong[]记录各个序列的末尾token位置
        prefill 时，模型会把 [T, hidden] 的 hidden states 按这些下标
        选成 [bs, hidden]，然后只对这 bs 个位置做 lm_head。
        这样避免为所有 T 个位置计算 [T, vocab] 的大 logits。

        注意：被选的是 hidden states，不是 logits；前面的 hidden
        仍然要计算（它们要产生 K/V、参与因果 attention）。

        decode 时每条请求本来就只有 1 个 token（T = bs），不需要选。
        """


class BaseAttnBackend(ABC):
    # 后端是否支持 CUDA graph 捕获。
    # torch_ref 是 Python 循环 + 动态 shape，不支持；
    # M10 接入 FlashInfer 后可以覆盖为 True。
    supports_cuda_graph: bool = False

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        """q/k/v 形状 [T, heads, head_dim]，返回 [T, num_qo_heads, head_dim]。"""

    @abstractmethod
    def prepare_metadata(self, batch: Batch) -> None:
        """在 forward 之前，把 batch.attn_metadata 填好。"""

    # ------------------------------------------------------------------
    # CUDA graph 相关接口：M6 才实现，这里先占位。
    # ------------------------------------------------------------------
    @abstractmethod
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None: ...

    @abstractmethod
    def prepare_for_capture(self, batch: Batch) -> None: ...

    @abstractmethod
    def prepare_for_replay(self, batch: Batch) -> None: ...
