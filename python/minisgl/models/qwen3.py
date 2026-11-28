"""Qwen3-0.6B 的模型实现（M2 版本）。

M2 的变化：

- `Qwen3Attention` 不再自己算 SDPA，而是把 QKV 交给 `AttentionLayer`；
- `AttentionLayer` 通过全局 `Context` 读取 positions、KV cache 和 attention 后端；
- 模型 forward 接收"本步要算的扁平 token" `[T]`，不再有 `[B, S]` 维度；
- `Qwen3ForCausalLM.forward(input_ids=None)`：不传时从 `ctx.batch.input_ids`
  取，和原仓库的接口一致。

M1 的 logits 验收仍然成立，只是现在走 paged attention + KV cache 路径。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from minisgl.core import get_global_ctx
from minisgl.layers import (
    AttentionLayer,
    BaseOP,
    LinearColParallelMerged,
    LinearRowParallel,
    LinearQKVMerged,
    LinearOProj,
    OPList,
    ParallelLMHead,
    RMSNorm,
    VocabParallelEmbedding,
    gelu_and_mul,
    silu_and_mul,
)

from .base import BaseLLMModel

if TYPE_CHECKING:
    from .config import ModelConfig


class Qwen3Attention(BaseOP):
    """QKV 投影 + QK-Norm + RoPE + attention 后端。"""

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        # 每个 rank 只计算自己的 Q heads，KV 按 GQA 布局切分或复制。
        self.qkv_proj = LinearQKVMerged(
            config.hidden_size,
            head_dim=config.head_dim,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            has_bias=False,
        )
        self.q_size = self.qkv_proj.q_size
        self.kv_size = self.qkv_proj.kv_size
        # 输入是本地 attention 输出；row parallel 求和后恢复完整 hidden。
        self.o_proj = LinearOProj(
            config.num_qo_heads * config.head_dim,
            config.hidden_size,
            has_bias=False,
        )

        # Qwen3 在每个 head 上额外做 RMSNorm，再进 RoPE。
        # 这两个对象同时被 AttentionLayer 引用；AttentionLayer 是 StateLessOP，
        # 不会重复收集权重，参数名仍然是 self_attn.q_norm.weight。
        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)

        self.attn = AttentionLayer(
            layer_id=layer_id,
            num_qo_heads=self.qkv_proj.num_qo_heads,
            num_kv_heads=self.qkv_proj.num_kv_heads,
            head_dim=config.head_dim,
            rotary_config=config.rotary_config,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [T, hidden] -> [T, hidden]。"""
        qkv = self.qkv_proj(x)
        o = self.attn(qkv)
        return self.o_proj(o)


class Qwen3MLP(BaseOP):
    """SwiGLU FFN：down_proj(silu(gate_proj(x)) * up_proj(x))。"""

    def __init__(self, config: ModelConfig) -> None:
        self.gate_up_proj = LinearColParallelMerged(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            has_bias=False,
        )
        self.down_proj = LinearRowParallel(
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
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(BaseOP):
    """embedding + N 层 decoder + 最终 norm。"""

    def __init__(self, config: ModelConfig) -> None:
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = OPList(
            [Qwen3DecoderLayer(config, i) for i in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: [T]（本步要算的 token），返回 [T, hidden]。"""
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
        from minisgl.distributed import get_distributed_info
        # 保存构造时布局，Engine 拒绝把旧模型放进另一套 TP 配置。
        self._tp_info = get_distributed_info()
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

    def forward(self) -> torch.Tensor:
        """返回 logits [bs, vocab]。

        只对每条请求的最后一个 token 做 lm_head：

        - prefill：hidden 是 [T, hidden]，用 get_last_indices 选出
          每条请求的最后一个位置，变成 [bs, hidden]；
        - decode：每条请求本来就只有 1 个 token，T = bs，不需要选。

        前面的 token 的 hidden 仍然会计算（它们要产生 K/V、参与因果
        attention），只是不再为它们做 vocab 维的投影。
        """
        batch = get_global_ctx().batch
        hidden = self.model(batch.input_ids)

        if batch.is_prefill:
            indices = batch.attn_metadata.get_last_indices(batch.size)
            hidden = hidden[indices]

        return self.lm_head(hidden)


__all__ = ["Qwen3ForCausalLM"]
