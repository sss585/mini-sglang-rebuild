"""Token embedding 与 lm_head。

Embedding 就是查表：
    weight: [num_embeddings, embedding_dim]
    forward(input_ids) -> weight[input_ids]

lm_head 是最后一层线性变换，把 hidden 投到词表大小：
    logits = x @ weight.T
如果 tie_word_embeddings=True，lm_head 直接复用 embedding 的权重，
checkpoint 里虽然也存了 lm_head.weight，但模型不需要它。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minisgl.layers.base import BaseOP, _join


class VocabParallelEmbedding(BaseOP):
    """词表 embedding。

    M1 只有 tp=1，所以权重是完整的 [num_embeddings, embedding_dim]。
    M9 做 Tensor Parallel 时，会把它按词表切分到各 rank，
    并在 forward 里做 all_reduce（见原仓库的同名类）。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # 占位张量；随后会被 load_state_dict 换成 checkpoint 里的真实权重。
        self.weight = torch.empty(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: 任意形状的整数 token id，输出形状 x.shape + [embedding_dim]。"""
        # F.embedding 要求索引是 int64；token pool 里可能是 int32，这里统一转一下。
        # M1 每个序列只有几个 token，这点转换成本可以忽略。
        return F.embedding(x.long(), self.weight)


class ParallelLMHead(VocabParallelEmbedding):
    """输出层：hidden -> vocab logits。

    两种模式：
    - 独立权重（tie_word_embeddings=False）：自己持有 [vocab, hidden] 权重；
    - 共享权重（tie_word_embeddings=True）：复用 embedding 的权重，
      此时 checkpoint 里的 lm_head.weight 必须被跳过。
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        tie_word_embeddings: bool = False,
        tied_embedding: VocabParallelEmbedding | None = None,
    ) -> None:
        super().__init__(num_embeddings, embedding_dim)

        self.bias = torch.empty(num_embeddings) if bias else None
        self.tied_embedding = tied_embedding

        # 两个参数必须同时成立或同时不成立，避免出现"说好共享却没有对象"
        assert (tied_embedding is not None) == tie_word_embeddings, (
            "tied_embedding 与 tie_word_embeddings 必须一致"
        )

        if tie_word_embeddings:
            # 共享模式下自己的 weight 永远用不到。
            # 删掉它：在真实设备上能省下一整张 [vocab, hidden] 的显存
            # （Qwen3-0.6B bf16 约 297 MiB）。
            del self.weight

    def state_dict(
        self,
        *,
        prefix: str = "",
        result: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        # 共享模式：lm_head 没有自己的参数，参数已经作为 embedding.weight 被收集
        if self.tied_embedding is not None:
            return result if result is not None else {}
        return super().state_dict(prefix=prefix, result=result)

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if self.tied_embedding is None:
            # 独立模式：按普通 BaseOP 的规则加载 weight / bias
            return super().load_state_dict(
                state_dict, prefix=prefix, _internal=_internal
            )

        # 共享模式：Qwen3 的 checkpoint 里仍然有 lm_head.weight
        # （两份数据完全相同），但模型不需要它。
        # 必须把它 pop 掉，否则顶层 load_state_dict 会报 "Unexpected keys"。
        for name in ("weight", "bias"):
            state_dict.pop(_join(prefix, name), None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 共享模式用 embedding 的权重；独立模式用自己的权重
        module = self.tied_embedding or self
        return F.linear(x, module.weight, self.bias)
