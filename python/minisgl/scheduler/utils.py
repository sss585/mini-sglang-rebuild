"""调度器共用的小数据结构（M3）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from minisgl.core import SamplingParams

    from .prefill import ChunkedReq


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

    # M4：如果这条请求的 prompt 还没 prefill 完，这里保存"最后一块"
    # 对应的 ChunkedReq。下一轮从这个对象的 cached_len 继续切。
    chunked_req: ChunkedReq | None = None #新增一块  

    @property
    def input_len(self) -> int:
        return len(self.input_ids)

    @property
    def output_len(self) -> int:
        return self.sampling_params.max_tokens


__all__ = ["PendingReq"]
