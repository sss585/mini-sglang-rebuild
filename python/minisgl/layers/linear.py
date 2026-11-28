"""线性层：完整复制、按输出维切分（column）、按输入维切分（row）。

PyTorch weight 存为 [out, in]，与论文中 x @ W 的 W 布局相反：
column parallel 切这里的 dim=0；row parallel 切这里的 dim=1。
权重加载器提供已切好的本地张量，层内不再重复切分。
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


class LinearColParallelMerged(LinearReplicated):
    """输出特征分片，输入在所有 rank 上完整复制，forward 无需通信。

    output_sizes=[gate_size, up_size] 时，本地输出为 [gate_r, up_r]，
    不是把融合矩阵简单切成两段。每个独立投影必须分别切分后再拼接。
    """

    def __init__(self, input_size: int, output_sizes: list[int], has_bias: bool = False):
        from minisgl.distributed import get_distributed_info
        size = get_distributed_info().tp_size
        if not output_sizes or any(n < 1 or n % size for n in output_sizes):
            raise ValueError("每个 column parallel 输出大小必须能被 tp_size 整除")
        self.output_sizes = tuple(output_sizes)
        self.local_output_sizes = tuple(n // size for n in output_sizes)
        super().__init__(input_size, sum(self.local_output_sizes), has_bias)


class LinearRowParallel(LinearReplicated):
    """输入特征分片，各 rank 只算部分和，再 all-reduce 得到完整输出。

    输入必须已经是本 rank 分片（通常来自前一个 column parallel）。
    bias 必须在求和之后只加一次，否则会被累加 tp_size 次。
    """

    def __init__(self, input_size: int, output_size: int, has_bias: bool = False):
        from minisgl.distributed import get_distributed_info
        size = get_distributed_info().tp_size
        if input_size < 1 or input_size % size:
            raise ValueError("row parallel 输入大小必须能被 tp_size 整除")
        super().__init__(input_size // size, output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from minisgl.distributed import all_reduce
        # tp=1 直接保留旧 F.linear 的 bias 路径，避免无谓改变算子/舍入。
        from minisgl.distributed import get_distributed_info
        if get_distributed_info().tp_size == 1:
            return super().forward(x)
        out = all_reduce(F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias


class LinearQKVMerged(LinearReplicated):
    """融合 Q/K/V 的 column parallel；GQA 支持 KV 分片或按组复制。

    每个 rank 输出 [Q_local, K_local, V_local]。KV heads < TP 时，
    某些 rank 保存相同 KV head 的副本，但它们的 Q heads 仍各不相同。
    """

    def __init__(self, input_size: int, *, head_dim: int, num_qo_heads: int,
                 num_kv_heads: int, has_bias: bool = False):
        from minisgl.distributed import get_distributed_info
        self.num_qo_heads, self.num_kv_heads = get_distributed_info().local_heads(
            num_qo_heads, num_kv_heads
        )
        self.q_size = self.num_qo_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        super().__init__(input_size, self.q_size + 2 * self.kv_size, has_bias)


class LinearOProj(LinearRowParallel):
    """Attention 输出投影：把本地 Q heads 的结果投影成 hidden，再求和。"""
