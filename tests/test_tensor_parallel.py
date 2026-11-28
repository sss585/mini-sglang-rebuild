"""M9：真实权重加载/融合分片、并行线性层、词表并行和两 rank 数学对齐。

测试使用小张量 + CPU Gloo，不需要两张 GPU，也不冒充多 GPU 性能验收。
"""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from safetensors.torch import save_file

from minisgl.distributed import DistributedInfo, distributed_context
from minisgl.layers import (
    LinearColParallelMerged, LinearRowParallel, LinearQKVMerged, LinearOProj,
    VocabParallelEmbedding, ParallelLMHead,
)
from minisgl.models.weight import load_weight
from minisgl.utils.mp import init_distributed, destroy_distributed


def raw_weights(kv_heads=2):
    torch.manual_seed(19)
    # Q=4 heads，D=2；hidden=6；FFN=8；词表=7（故意不能整除 TP=2）。
    prefix = "model.layers.0."
    shapes = {
        "self_attn.q_proj.weight": (8, 6),
        "self_attn.k_proj.weight": (kv_heads * 2, 6),
        "self_attn.v_proj.weight": (kv_heads * 2, 6),
        "self_attn.o_proj.weight": (6, 8),
        "mlp.gate_proj.weight": (8, 6),
        "mlp.up_proj.weight": (8, 6),
        "mlp.down_proj.weight": (6, 8),
    }
    weights = {prefix + k: torch.randn(shape) for k, shape in shapes.items()}
    weights["model.embed_tokens.weight"] = torch.randn(7, 6)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()
    return weights


def model_config(kv_heads=2):
    return SimpleNamespace(num_qo_heads=4, num_kv_heads=kv_heads, head_dim=2)


def test_shards(folder, kv_heads):
    raw = raw_weights(kv_heads)
    save_file(raw, str(Path(folder, "model.safetensors")))
    pieces = []
    for rank in range(2):
        with distributed_context(DistributedInfo(tp_size=2, tp_rank=rank)):
            weights = dict(load_weight(folder, torch.device("cpu"), model_config=model_config(kv_heads)))
            pieces.append(weights)
            qkv = weights["model.layers.0.self_attn.qkv_proj.weight"]
            local_kv = max(1, kv_heads // 2) * 2
            q, k, v = qkv.split([4, local_kv, local_kv])
            assert torch.equal(q, raw["model.layers.0.self_attn.q_proj.weight"][rank*4:(rank+1)*4])
            # KV=1 时两个 rank 复制同一个 head；KV=2 时每 rank 切一个。
            begin = rank * 2 if kv_heads == 2 else 0
            for name, part in (("k", k), ("v", v)):
                assert torch.equal(part, raw[f"model.layers.0.self_attn.{name}_proj.weight"][begin:begin+2])
            gate, up = weights["model.layers.0.mlp.gate_up_proj.weight"].chunk(2)
            for name, part in (("gate", gate), ("up", up)):
                assert torch.equal(part, raw[f"model.layers.0.mlp.{name}_proj.weight"][rank*4:(rank+1)*4])
    assert torch.equal(torch.cat([p["model.layers.0.self_attn.o_proj.weight"] for p in pieces], dim=1), raw["model.layers.0.self_attn.o_proj.weight"])
    vocab = torch.cat([p["model.embed_tokens.weight"] for p in pieces])
    assert vocab.shape == (8, 6)
    assert torch.equal(vocab[:7], raw["model.embed_tokens.weight"])
    assert torch.count_nonzero(vocab[7:]) == 0


def test_invalid_heads():
    for q, kv, size in ((3, 1, 2), (8, 3, 2), (12, 3, 4)):
        try:
            DistributedInfo(tp_size=size).local_heads(q, kv)
        except ValueError:
            pass
        else:
            raise AssertionError("非法 head 分片未拒绝")


def layer_worker(rank, rendezvous, folder):
    torch.set_num_threads(1)
    init_distributed(DistributedInfo(tp_size=2, tp_rank=rank), init_method=rendezvous)
    try:
        raw = raw_weights()
        local = dict(load_weight(folder, torch.device("cpu"), model_config=model_config()))
        torch.manual_seed(27)
        x = torch.randn(3, 6)
        qkv = LinearQKVMerged(6, head_dim=2, num_qo_heads=4, num_kv_heads=2)
        qkv.load_state_dict({"weight": local["model.layers.0.self_attn.qkv_proj.weight"]})
        expected = [F.linear(x, raw[f"model.layers.0.self_attn.{p}_proj.weight"]) for p in ("q", "k", "v")]
        actual = qkv(x).split([4, 2, 2], dim=-1)
        for got, full in zip(actual, expected):
            assert torch.allclose(got, full.chunk(2, dim=-1)[rank], atol=1e-6)
        # Column -> Row，中间分片不 gather，row 求和后恢复完整 hidden。
        col = LinearColParallelMerged(6, [8, 8], has_bias=True)
        row = LinearRowParallel(8, 6, has_bias=True)
        gate = raw["model.layers.0.mlp.gate_proj.weight"]
        up = raw["model.layers.0.mlp.up_proj.weight"]
        bias = torch.arange(16).float() / 10
        local_bias = torch.cat([b.chunk(2)[rank] for b in bias.chunk(2)])
        col.load_state_dict({"weight": local["model.layers.0.mlp.gate_up_proj.weight"], "bias": local_bias})
        down = raw["model.layers.0.mlp.down_proj.weight"]
        row_bias = torch.arange(6).float()
        row.load_state_dict({"weight": local["model.layers.0.mlp.down_proj.weight"], "bias": row_bias})
        g, u = col(x).chunk(2, dim=-1)
        result = row(F.silu(g) * u)
        fg, fu = F.linear(x, torch.cat([gate, up]), bias).chunk(2, dim=-1)
        assert torch.allclose(result, F.linear(F.silu(fg)*fu, down, row_bias), atol=2e-5)
        o = LinearOProj(8, 6)
        assert o.weight.shape == (6, 4)
        emb = VocabParallelEmbedding(7, 6)
        emb.load_state_dict({"weight": local["model.embed_tokens.weight"]})
        ids = torch.tensor([0, 3, 4, 6])
        assert torch.equal(emb(ids), F.embedding(ids, raw["model.embed_tokens.weight"]))
        for tied in (True, False):
            head = ParallelLMHead(7, 6, tie_word_embeddings=tied, tied_embedding=emb if tied else None)
            head.load_state_dict({"weight": local["lm_head.weight"]})
            logits = head(x)
            assert logits.shape == (3, 7)
            assert torch.allclose(logits, F.linear(x, raw["lm_head.weight"]), atol=1e-6)
    finally:
        destroy_distributed()


def main():
    test_invalid_heads()
    with tempfile.TemporaryDirectory() as folder:
        test_shards(folder, kv_heads=1)
        test_shards(folder, kv_heads=2)
        mp.spawn(layer_worker, args=(Path(folder, "group").as_uri(), folder), nprocs=2, join=True)
    print("ALL PASS: weight shards / GQA replication / parallel layers / vocab padding")


if __name__ == "__main__":
    main()
