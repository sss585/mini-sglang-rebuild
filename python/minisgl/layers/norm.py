"""RMSNorm（Root Mean Square Layer Normalization）。

公式（对最后一维，也就是 hidden_size 这一维做归一化）：

    rms(x) = sqrt(mean(x^2) + eps)
    y      = x / rms(x) * weight

逐元素说明：
- mean(x^2)：只算平方的均值，不减均值（LayerNorm 才减均值）；
- eps：防止 x 全为 0 时除以 0；
- weight：每个通道一个可学习缩放系数，初始为 1；
- 没有 bias。

为什么 LLM 用 RMSNorm：
- 比 LayerNorm 少了减均值和 bias，计算更便宜、访存更少；
- 在 Transformer 里效果足够好，Llama / Qwen 系列都用它。
"""

from __future__ import annotations

import torch

from minisgl.layers.base import BaseOP


class RMSNorm(BaseOP):
    """RMSNorm 算子。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        # eps 是 Python float，不是 torch.Tensor。
        # BaseOP.state_dict 只收集 Tensor 属性，所以 eps 不会出现在权重里。
        self.eps = eps

        # weight 是可学习参数，形状 [hidden_size]。
        # 用 ones 初始化：训练开始时可学习缩放等于"不缩放"。
        # 推理时它会被 load_state_dict 换成 checkpoint 里的真实权重。
        self.weight = torch.ones(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x 的形状通常是 [..., hidden_size]，最后一维做归一化。"""
        dtype = x.dtype

        # 与 HF 的 Qwen3RMSNorm 保持一致：统计量在 float32 里计算。
        # 原因：bf16 只有 8 位有效位数，x^2 再求和很容易丢精度；
        # 升到 fp32 算完再转回来，数值更稳。
        x32 = x.float()

        # mean(dim=-1, keepdim=True)：
        # - dim=-1 表示对最后一维（hidden_size）求均值；
        # - keepdim=True 保留该维度为 1，形状 [..., 1]，
        #   这样才能和 x 广播相除。如果不保留，维度会被压掉，广播会出错。
        var = x32.pow(2).mean(dim=-1, keepdim=True)
        # dim决定压缩的维度，0，1，2--- -1指的是最后一维---压掉列维度，输出一行值
        # keepdim 保留原来shape，仍然是二维 1*N 和后续对应

        # torch.rsqrt(v) = 1 / sqrt(v)，比先 sqrt 再除少一次运算。
        x32 = x32 * torch.rsqrt(var + self.eps)

        # 先转回输入 dtype，再乘 weight，保证输出 dtype 与输入一致。
        # weight.to(dtype)：正常情况下权重已经是模型 dtype；
        # 这里显式转换是为了在测试里用 fp32 权重 + bf16 输入时也不出错。
        return self.weight.to(dtype) * x32.to(dtype)#w和x都显式转
