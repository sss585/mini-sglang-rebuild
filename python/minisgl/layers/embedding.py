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
    """按词表维分片：各 rank 查自己的区间，区间外输出零，再求和。

    词表不足整除时每个 rank 都分配 ceil(vocab/TP) 行，尾部补零。
    all-gather logits 后必须裁掉补齐行，避免采到不存在的 token。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        from minisgl.distributed import get_distributed_info
        info = get_distributed_info()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.local_vocab_size = (num_embeddings + info.tp_size - 1) // info.tp_size
        self.vocab_start = info.tp_rank * self.local_vocab_size
        self.vocab_end = min(num_embeddings, self.vocab_start + self.local_vocab_size)
        # 加载器提供已经切好、补齐的本地分片。
        self.weight = torch.empty(self.local_vocab_size, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: 全局 token ID，输出仍是完整 hidden，所有 rank 相同。"""
        from minisgl.distributed import all_reduce, get_distributed_info
        if get_distributed_info().tp_size == 1:
            return F.embedding(x.long(), self.weight)
        mask = (x >= self.vocab_start) & (x < self.vocab_end)
        # 区间外不能拿负数/过大下标查表，先安全映射到本地第 0 行。
        local_ids = torch.where(mask, x - self.vocab_start, 0).long()
        out = F.embedding(local_ids, self.weight)
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return all_reduce(out)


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

        self.bias = torch.empty(self.local_vocab_size) if bias else None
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
        from minisgl.distributed import all_gather
        module = self.tied_embedding or self
        local_logits = F.linear(x, module.weight, self.bias)
        # 每个 rank 得到完整词表，保持 Sampler 接口不变；裁掉补齐词表。
        return all_gather(local_logits, dim=-1)[..., :self.num_embeddings]
