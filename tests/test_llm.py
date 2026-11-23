"""M7: 进程内 LLM.generate（需要 GPU + 模型）。

运行：
    scripts/run_rebuild.sh tests/test_llm.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from _model import MODEL_PATH
from minisgl.core import SamplingParams
from minisgl.engine import EngineConfig
from minisgl.llm import LLM

ROOT = Path(__file__).resolve().parents[1]
REF_TOKENS = ROOT / "oracle/out/hf.json"


_LLM: LLM | None = None


def make_llm() -> LLM:
    """多个测试共用一份模型，避免重复加载。"""
    global _LLM
    if _LLM is not None:
        return _LLM

    config = EngineConfig(
        model_path=MODEL_PATH,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        page_size=1,
        max_running_req=2,
        max_seq_len=16,
        num_pages=64,
        cuda_graph_max_bs=0,
    )
    _LLM = LLM(MODEL_PATH, engine_config=config)
    return _LLM


def test_generate_text_prompt() -> None:
    llm = make_llm()
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    result = llm.generate(
        hf["prompt"],
        SamplingParams(max_tokens=8),
    )[0]

    print(f"  token_ids = {result['token_ids']}")
    print(f"  text      = {result['text']!r}")
    assert result["token_ids"] == hf["output_ids"]
    assert result["text"] == hf["text"]


def test_generate_token_prompt() -> None:
    llm = make_llm()
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    # 直接把 token ids 当 prompt，不再 tokenize
    result = llm.generate(
        hf["input_ids"],
        SamplingParams(max_tokens=8),
    )[0]

    print(f"  token_ids = {result['token_ids']}")
    assert result["token_ids"] == hf["output_ids"]


def test_generate_two_prompts_in_one_batch() -> None:
    llm = make_llm()
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    results = llm.generate(
        [hf["prompt"], hf["prompt"]],
        SamplingParams(max_tokens=4),
    )

    assert len(results) == 2
    expected = hf["output_ids"][:4]
    print(f"  batch[0] = {results[0]['token_ids']}")
    print(f"  batch[1] = {results[1]['token_ids']}")
    assert results[0]["token_ids"] == expected
    assert results[1]["token_ids"] == expected


def main() -> None:
    test_generate_text_prompt()
    test_generate_token_prompt()
    test_generate_two_prompts_in_one_batch()
    print("ALL PASS")


if __name__ == "__main__":
    main()
