"""SwiGLU / GeGLU 使用的门控激活函数。

模型的 FFN 把 gate 和 up 两个投影拼在一起（见 weight.py 的融合）：

    x -> [gate | up]  （最后一维是 2 * intermediate_size）

这里先拆成两半，再计算：

    silu_and_mul(x) = silu(gate) * up
    gelu_and_mul(x) = gelu(gate) * up

为什么要拼在一起：模型里用一次 Linear 算出 gate 和 up，
减少一次矩阵乘的调用和权重搬运；拆分只是在激活函数里做切片。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def silu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """x[..., :d] 是 gate，x[..., d:] 是 up，d = 最后一维的一半。"""
    d = x.shape[-1] // 2
    gate = x[..., :d]
    up = x[..., d:]

    # silu(x) = x * sigmoid(x)
    y = F.silu(gate) * up

    if out is not None:
        # 支持调用方提供输出缓冲，避免额外分配（M6/CUDA graph 会用到）
        out.copy_(y)
        return out
    return y


def gelu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """与 silu_and_mul 相同，只是激活函数换成 GELU。"""
    d = x.shape[-1] // 2
    gate = x[..., :d]
    up = x[..., d:]

    y = F.gelu(gate) * up

    if out is not None:
        out.copy_(y)
        return out
    return y
