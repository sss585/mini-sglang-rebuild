"""Qwen3-0.6B 的模型实现（M1 版本）。

M1 的目标：单序列、无 KV cache、一次完整前向，logits 与 HF 对齐。

与原仓库的差异（M1 刻意简化）：
- 原仓库的 attention 通过 Context/attn_metadata 接 KV cache 和 FlashInfer；
  M1 直接用 F.scaled_dot_product_attention(is_causal=True) 算整段 attention。
- 原仓库用 RMSNormFused 把 residual 加法融进 norm；
  M1 用普通 RMSNorm + 显式残差加法。
- 原仓库的 forward 从全局 Context 取 input_ids；
  M1 直接接收 input_ids 参数。

这些差异会在 M2/M3/M6 里逐步收敛到原仓库的接口。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from minisgl.layers import (
    BaseOP,
    LinearReplicated,
    OPList,
    ParallelLMHead,
    RMSNorm,
    VocabParallelEmbedding,
    gelu_and_mul,
    get_rope,
    silu_and_mul,
)

from .base import BaseLLMModel

if TYPE_CHECKING:
    from .config import ModelConfig


class Qwen3Attention(BaseOP):
    """GQA + QK-Norm + RoPE + causal SDPA。"""

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        _ = layer_id  # M1 所有层结构相同；保留参数是为了和原仓库接口一致
        self.num_qo_heads = config.num_qo_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim

        self.q_size = self.num_qo_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # QKV 融合成一个 Linear：
        #   [hidden] -> [q_size + k_size + v_size]
        # 权重来自 load_weight 里 q/k/v 的拼接。
        self.qkv_proj = LinearReplicated(
            config.hidden_size,
            self.q_size + 2 * self.kv_size,
            has_bias=False,
        )
        self.o_proj = LinearReplicated(
            self.q_size,
            config.hidden_size,
            has_bias=False,
        )

        # Qwen3 在每个 head 上额外做 RMSNorm，再进 RoPE。
        # 注意这里的归一化维度是 head_dim（128），不是 hidden_size。
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # 所有层共享同一个 RoPE 对象（get_rope 内部缓存）。
        rope = config.rotary_config
        scaling = tuple(rope.scaling.items()) if rope.scaling is not None else None
        self.rope = get_rope(
            config.head_dim,
            rope.rotary_dim,
            rope.max_position,
            rope.base,
            scaling,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, seq, hidden] -> [batch, seq, hidden]。"""
        batch, seq, _ = x.shape

        qkv = self.qkv_proj(x)  # [B, S, q_size + 2 * kv_size]
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # 拆成多头：[B, S, heads, head_dim]
        q = q.view(batch, seq, self.num_qo_heads, self.head_dim)
        k = k.view(batch, seq, self.num_kv_heads, self.head_dim)
        v = v.view(batch, seq, self.num_kv_heads, self.head_dim)

        # QK-Norm：对每个 head 的 head_dim 维做 RMSNorm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # RoPE：把位置索引重复到 batch 维，再展平成 [B*S, heads, head_dim]
        positions = torch.arange(seq, device=x.device).repeat(batch)
        q, k = self.rope(
            positions,
            q.reshape(batch * seq, self.num_qo_heads, self.head_dim),
            k.reshape(batch * seq, self.num_kv_heads, self.head_dim),
        )
        q = q.view(batch, seq, self.num_qo_heads, self.head_dim)
        k = k.view(batch, seq, self.num_kv_heads, self.head_dim)

        # SDPA 需要 [B, heads, S, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # GQA：把每个 KV head 复制 num_qo_heads / num_kv_heads 次。
        # 顺序必须是 [k0, k0, k1, k1, ...]，HF 的 repeat_kv 也是这样。
        repeat = self.num_qo_heads // self.num_kv_heads
        if repeat > 1:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        # M1 是完整的因果自注意力；scale 显式写成 1/sqrt(head_dim)，
        # 与 HF 的 Qwen3SdpaAttention 保持一致。
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=self.head_dim**-0.5,
        )  # [B, num_qo_heads, S, D]

        out = out.transpose(1, 2).reshape(batch, seq, self.q_size)
        return self.o_proj(out)


class Qwen3MLP(BaseOP):
    """SwiGLU FFN：down_proj(silu(gate_proj(x)) * up_proj(x))。"""

    def __init__(self, config: ModelConfig) -> None:
        # gate 和 up 融合成一个 Linear：[hidden] -> [2 * intermediate]
        self.gate_up_proj = LinearReplicated(
            config.hidden_size,
            2 * config.intermediate_size,
            has_bias=False,
        )
        self.down_proj = LinearReplicated(
            config.intermediate_size,
            config.hidden_size,
            has_bias=False,
        )

        if config.hidden_act == "silu":
            self.act = silu_and_mul
        elif config.hidden_act in ("gelu", "gelu_pytorch_tanh"):
            self.act = gelu_and_mul
        else:
            raise ValueError(f"Unsupported activation: {config.hidden_act}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_up_proj(x)))


class Qwen3DecoderLayer(BaseOP):
    """一个完整的 decoder block：

        x = x + Attention(RMSNorm(x))
        x = x + MLP(RMSNorm(x))
    """

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        self.self_attn = Qwen3Attention(config, layer_id)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # pre-norm + 残差
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(BaseOP):
    """embedding + N 层 decoder + 最终 norm。"""

    def __init__(self, config: ModelConfig) -> None:
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        # OPList 让 28 层在 state_dict 里变成 layers.0、layers.1 ...
        self.layers = OPList(
            [Qwen3DecoderLayer(config, i) for i in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers.op_list:
            x = layer(x)
        return self.norm(x)


class Qwen3ForCausalLM(BaseLLMModel):
    """完整模型：参数名与 HF checkpoint 一致。

        model.embed_tokens.weight
        model.layers.N....
        model.norm.weight
        lm_head.weight      （tied 时会被跳过）
    """

    def __init__(self, config: ModelConfig) -> None:
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=(
                self.model.embed_tokens if config.tie_word_embeddings else None
            ),
        )
        super().__init__()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # M1 直接接收 input_ids；M3 会改成从全局 Context 取。
        hidden = self.model(input_ids)
        return self.lm_head(hidden)


__all__ = ["Qwen3ForCausalLM"]
