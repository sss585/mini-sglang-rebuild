"""M9：真实两进程 Gloo 小模型，覆盖 prefill/decode、KV 复制和采样一致性。"""
from __future__ import annotations

from pathlib import Path
import tempfile

import torch
import torch.multiprocessing as mp
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM as HFModel

from minisgl.core import SamplingParams
from minisgl.distributed import DistributedInfo, all_gather
from minisgl.engine import Engine, EngineConfig
from minisgl.engine.engine import _estimate_num_pages
from minisgl.scheduler import Scheduler
from minisgl.utils.mp import init_distributed, destroy_distributed


def make_config(folder, **kwargs):
    return EngineConfig(
        model_path=str(folder), device=torch.device("cpu"), dtype=torch.float32,
        max_running_req=2, max_seq_len=12, num_pages=kwargs.pop("num_pages", 20),
        **kwargs,
    )


def generate(engine, *, random=False, seed=71):
    trace = []
    original = engine.model.forward

    def capture():
        logits = original()
        trace.append(logits.detach().clone())
        return logits

    engine.model.forward = capture
    try:
        scheduler = Scheduler(engine)
        params = SamplingParams(max_tokens=4, temperature=0.8 if random else 0.0)
        uid = scheduler.add_request(torch.tensor([1, 3, 6]), params)
        torch.manual_seed(seed)
        result = scheduler.run()[uid]
        scheduler.cache_manager.check_integrity()
        assert scheduler.table_manager.available_size == 2
        return result, trace
    finally:
        engine.model.forward = original


def worker(rank, rendezvous, root):
    torch.set_num_threads(1)
    init_distributed(DistributedInfo(tp_size=2, tp_rank=rank), init_method=rendezvous)
    try:
        for kv in (1, 2):
            for tied in (False, True):
                folder = Path(root, f"kv{kv}-tied{int(tied)}")
                config = make_config(folder, tp_size=2, tp_rank=rank, num_pages=24 if rank == 0 else 20)
                # 每 rank 的权重/KV 都是本地分片；页数必须取全组最小值。
                engine = Engine.from_config(config)
                assert engine.num_pages == 20
                cache = engine.ctx.kv_cache
                assert cache.num_kv_heads == 1
                local_qkv = engine.model.model.layers.op_list[0].self_attn.qkv_proj
                assert local_qkv.weight.shape == (8, 8)
                expected = torch.load(folder / "expected.pt", weights_only=True)
                tokens, trace = generate(engine)
                assert tokens == expected["tokens"]
                for got, want in zip(trace, expected["logits"], strict=True):
                    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
                # 故意让 RNG 不同：没有 rank0 广播，各 rank 会抽到不同 token。
                random_tokens, _ = generate(engine, random=True, seed=71 + rank)
                gathered = all_gather(torch.tensor(random_tokens), dim=0).view(2, -1)
                assert torch.equal(gathered[0], gathered[1])
                assert random_tokens == expected["random_tokens"]
                assert max(random_tokens) < 7
                pages = _estimate_num_pages(config, 4096, 4096)
                # 2(K/V)*2(D)*1(local KV)*4(dtype)*2(layers) = 32 bytes/page。
                assert pages == 2048 // 32
                # 公开构造器也必须协商容量，不能仅依赖 from_config 的保护。
                direct = Engine(
                    engine.model, config.model_config, device=torch.device("cpu"),
                    dtype=torch.float32, max_running_req=2, max_seq_len=12,
                    num_pages=24 if rank == 0 else 20,
                )
                assert direct.num_pages == 20
                direct_tokens, _ = generate(direct)
                assert direct_tokens == expected["tokens"]
        try:
            Engine.from_config(make_config(Path(root, "kv1-tied0")))
        except RuntimeError:
            pass
        else:
            raise AssertionError("未拒绝 EngineConfig 与 WORLD 布局不匹配")
    finally:
        destroy_distributed()


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        for kv in (1, 2):
            for tied in (False, True):
                folder = Path(root, f"kv{kv}-tied{int(tied)}")
                folder.mkdir()
                config = Qwen3Config(
                    vocab_size=7, hidden_size=8, intermediate_size=12,
                    num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=kv, head_dim=2, max_position_embeddings=32,
                    tie_word_embeddings=tied, attention_dropout=0.0,
                    architectures=["Qwen3ForCausalLM"],
                )
                config.save_pretrained(folder)
                torch.manual_seed(13)
                hf = HFModel(config).eval()
                save_file({k: v.detach().clone() for k, v in hf.state_dict().items()}, str(folder / "model.safetensors"))
                engine = Engine.from_config(make_config(folder))
                tokens, logits = generate(engine)
                ids = [1, 3, 6]
                with torch.inference_mode():
                    for token, actual in zip(tokens, logits, strict=True):
                        want = hf(torch.tensor([ids])).logits[:, -1]
                        torch.testing.assert_close(actual, want, atol=2e-6, rtol=2e-5)
                        ids.append(token)
                random_tokens, _ = generate(engine, random=True)
                torch.save({"tokens": tokens, "logits": logits, "random_tokens": random_tokens}, folder / "expected.pt")
        mp.spawn(worker, args=(Path(root, "group").as_uri(), root), nprocs=2, join=True)
    print("ALL PASS: tiny Qwen3 TP=1/HF/TP=2 / local KV / min pages / rank0 sampling")


if __name__ == "__main__":
    main()
