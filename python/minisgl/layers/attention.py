"""AttentionLayer：QKV 投影之后到 attention 输出之间的胶水层。

它负责：
1. 把融合的 qkv 拆成 q / k / v；
2. 对 q/k 做 QK-Norm（可选）；
3. 对 q/k 做 RoPE；
4. 把 q/k/v 交给 attention 后端（后端负责写 KV cache、gather、算 attention）。

注意：AttentionLayer 本身不持有可学习参数（继承 StateLessOP）。
q_norm / k_norm 由外层模块持有并传进来，这样 state_dict 里
参数名仍然是 `...self_attn.q_norm.weight`，不会被这个中间层改写。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from minisgl.core import get_global_ctx
from minisgl.layers.base import StateLessOP
from minisgl.layers.rotary import get_rope

if TYPE_CHECKING:
    from minisgl.layers.norm import RMSNorm
    from minisgl.models.config import RotaryConfig


class AttentionLayer(StateLessOP):
    def __init__(
        self,
        layer_id: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_config: RotaryConfig,
        q_norm: RMSNorm | None = None,
        k_norm: RMSNorm | None = None,
    ) -> None:
        assert num_qo_heads % num_kv_heads == 0

        self.layer_id = layer_id
        self.head_dim = head_dim
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads

        # 融合 qkv 的输出维度：
        #   q: num_qo_heads * head_dim
        #   k: num_kv_heads * head_dim
        #   v: num_kv_heads * head_dim
        self.qo_attn_dim = num_qo_heads * head_dim
        self.kv_attn_dim = num_kv_heads * head_dim

        # 所有层共享同一个 RoPE 对象（get_rope 内部缓存）。
        scaling = (
            tuple(rotary_config.scaling.items()) if rotary_config.scaling else None
        )
        self.rotary = get_rope(
            head_dim=head_dim,
            rotary_dim=rotary_config.rotary_dim,
            max_position=rotary_config.max_position,
            base=rotary_config.base,
            rope_scaling=scaling,
        )

        # Qwen3 有 q_norm/k_norm；Llama 传 None 即可。
        self.q_norm = q_norm
        self.k_norm = k_norm

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        """qkv: [T, q_dim + 2 * kv_dim] -> [T, q_dim]。"""
        ctx = get_global_ctx()

        q, k, v = qkv.split(
            [self.qo_attn_dim, self.kv_attn_dim, self.kv_attn_dim],
            dim=-1,
        )
        q = q.view(-1, self.num_qo_heads, self.head_dim)  # [T, Hq, D]
        k = k.view(-1, self.num_kv_heads, self.head_dim)  # [T, Hkv, D]
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        # QK-Norm 作用在每个 head 的 head_dim 上
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        # positions 来自当前 batch（扁平 [T]）
        q, k = self.rotary(ctx.batch.positions, q, k)

        # 后端负责：store_kv -> gather -> attention
        o = ctx.attn_backend.forward(q, k, v, self.layer_id, ctx.batch)
        return o.reshape(-1, self.qo_attn_dim)
