"""M1: layers/embedding.py 的 token embedding 与 tied lm_head。

运行（RED）：
    scripts/run_rebuild.sh tests/test_embedding.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minisgl.layers.embedding import ParallelLMHead, VocabParallelEmbedding


def test_embedding_lookup() -> None:
    emb = VocabParallelEmbedding(num_embeddings=5, embedding_dim=4)
    emb.weight = torch.arange(20, dtype=torch.float32).reshape(5, 4)

    ids = torch.tensor([[0, 2], [4, 1]])
    out = emb(ids)

    assert out.shape == (2, 2, 4)
    assert torch.equal(out, emb.weight[ids])


def test_embedding_state_dict_name() -> None:
    emb = VocabParallelEmbedding(5, 4)
    assert set(emb.state_dict()) == {"weight"}


def test_tied_lm_head_shares_weight() -> None:
    emb = VocabParallelEmbedding(num_embeddings=5, embedding_dim=4)
    emb.weight = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    head = ParallelLMHead(
        num_embeddings=5,
        embedding_dim=4,
        tie_word_embeddings=True,
        tied_embedding=emb,
    )

    x = torch.randn(2, 4)
    assert torch.allclose(head(x), F.linear(x, emb.weight))


def test_tied_lm_head_ignores_checkpoint_weight() -> None:
    """tie_word_embeddings=True 时，checkpoint 里的 lm_head.weight 不应报错。"""
    emb = VocabParallelEmbedding(5, 4)
    head = ParallelLMHead(
        num_embeddings=5,
        embedding_dim=4,
        tie_word_embeddings=True,
        tied_embedding=emb,
    )

    assert head.state_dict() == {}

    state = {
        "lm_head.weight": torch.zeros(5, 4),
        "other.key": torch.zeros(1),
    }
    head.load_state_dict(state, prefix="lm_head")

    assert "lm_head.weight" not in state  # 被 pop 掉
    assert "other.key" in state          # 不归它管，保留


def test_untied_lm_head_has_own_weight() -> None:
    head = ParallelLMHead(num_embeddings=5, embedding_dim=4)
    head.weight = torch.randn(5, 4)

    x = torch.randn(2, 4)
    assert torch.allclose(head(x), F.linear(x, head.weight))
    assert set(head.state_dict()) == {"weight"}


def main() -> None:
    test_embedding_lookup()
    test_embedding_state_dict_name()
    test_tied_lm_head_shares_weight()
    test_tied_lm_head_ignores_checkpoint_weight()
    test_untied_lm_head_has_own_weight()
    print("ALL PASS")


if __name__ == "__main__":
    main()
