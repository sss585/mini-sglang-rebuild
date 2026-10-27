"""线性层。

M1 只需要 LinearReplicated：每个 rank 都持有完整权重，不做切分。
M9 会再加 Column/Row Parallel 等变体（与原仓库同名）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minisgl.layers.base import BaseOP


class LinearReplicated(BaseOP):
    """普通线性层：y = x @ weight.T + bias。

    权重布局与 PyTorch 一致：
        weight: [output_size, input_size]
        bias:   [output_size] 或 None
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool = False,
    ) -> None:
        # 占位张量；load_state_dict 会换成 checkpoint 里的真实权重。
        self.weight = torch.empty(output_size, input_size)
        self.bias = torch.empty(output_size) if has_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.linear 会自动处理任意前置维度：
        #   [..., input_size] -> [..., output_size]
        # bias 为 None 时就是纯矩阵乘。
        return F.linear(x, self.weight, self.bias)
