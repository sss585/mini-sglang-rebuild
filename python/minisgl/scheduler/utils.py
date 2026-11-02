"""调度器共用的小数据结构（M3）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from minisgl.core import SamplingParams


@dataclass
class PendingReq:
    """还没被调度进 GPU 的请求。

    它和 `Req` 的区别：

    - `PendingReq` 只有用户输入和采样参数，还没有 table 行号；
    - 被调度器选中、分配了 table 行之后，才变成 `Req`。

    M4 做 chunked prefill 时会在这里加 `chunked_req` 字段，
    记录"这个请求上一次已经 prefill 到哪一块"。
    """

    uid: int
    input_ids: torch.Tensor  # CPU
    sampling_params: SamplingParams

    @property
    def input_len(self) -> int:
        return len(self.input_ids)

    @property
    def output_len(self) -> int:
        return self.sampling_params.max_tokens


__all__ = ["PendingReq"]
