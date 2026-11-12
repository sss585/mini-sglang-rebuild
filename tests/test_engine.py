"""M6: Engine 从配置构建、权重加载、页数计算、dummy page。

运行（需要 GPU + 本地 Qwen3-0.6B）：
    scripts/run_rebuild.sh tests/test_engine.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from _model import MODEL_PATH
from minisgl.core import SamplingParams
from minisgl.engine import Engine, EngineConfig
from minisgl.engine.engine import _estimate_num_pages
from minisgl.scheduler import Scheduler

ROOT = Path(__file__).resolve().parents[1]
REF_LOGITS = ROOT / "oracle/out/hf_logits_bf16.npz"
REF_TOKENS = ROOT / "oracle/out/hf.json"


def make_config(**overrides) -> EngineConfig:
    values = dict(
        model_path=MODEL_PATH,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        page_size=1,
        max_running_req=2,
        max_seq_len=16,
        num_pages=64,
        cuda_graph_max_bs=0,
    )
    values.update(overrides)
    return EngineConfig(**values)


def test_config_reads_hf_config() -> None:
    config = make_config()
    assert config.model_config.num_layers == 28
    assert config.model_config.vocab_size == 151936
    assert config.max_position > 0


def test_estimate_num_pages_matches_hand_calculation() -> None:
    config = make_config(num_pages=None, memory_ratio=0.5)
    free_before = 8 << 30
    model_memory = 1 << 30
    free_after = free_before - model_memory

    pages = _estimate_num_pages(config, free_before, free_after)

    model_config = config.model_config
    cache_per_page = (
        2
        * model_config.head_dim
        * model_config.num_kv_heads
        * config.page_size
        * config.dtype.itemsize
        * model_config.num_layers
    )
    expected = (
        int(config.memory_ratio * free_before) - model_memory
    ) // cache_per_page
    print(f"  num_pages = {pages}, expected = {expected}")
    assert pages == expected > 0


def test_engine_from_config_loads_model_and_serves() -> None:
    config = make_config()
    engine = Engine.from_config(config)

    assert engine.num_pages == 64
    assert engine.dummy_req.table_idx == engine.max_running_req
    assert engine.page_table.shape == (engine.max_running_req + 1, 16)

    # dummy 行指向 dummy 页的最后一个槽位
    expected_dummy = (engine.num_pages + 1) * engine.page_size - 1
    assert torch.all(engine.page_table[engine.max_running_req] == expected_dummy)

    # torch_ref 不支持 CUDA graph，GraphRunner 应该自动关闭
    assert engine.graph_runner.max_graph_bs == 0
    assert engine.graph_runner.graph_map == {}
    assert engine.graph_runner.disabled_reason

    prompt = torch.from_numpy(
        np.load(REF_LOGITS)["input_ids"]
    ).long()
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    scheduler = Scheduler(engine)
    uid = scheduler.add_request(prompt, SamplingParams(max_tokens=8))
    tokens = scheduler.run()[uid]

    print(f"  engine.from_config -> {tokens}")
    assert tokens == hf["output_ids"]


def test_pad_batch_keeps_real_requests_when_graph_disabled() -> None:
    from minisgl.core import Batch, Req

    config = make_config()
    engine = Engine.from_config(config)

    req = Req(
        input_ids=torch.tensor([1, 2, 3]),
        table_idx=0,
        cached_len=0,
        output_len=1,
    )
    batch = Batch(reqs=[req], phase="decode")
    engine.graph_runner.pad_batch(batch)

    assert batch.padded_reqs == batch.reqs
    assert batch.padded_size == 1


def main() -> None:
    test_config_reads_hf_config()
    test_estimate_num_pages_matches_hand_calculation()
    test_engine_from_config_loads_model_and_serves()
    test_pad_batch_keeps_real_requests_when_graph_disabled()
    print("ALL PASS")


if __name__ == "__main__":
    main()
