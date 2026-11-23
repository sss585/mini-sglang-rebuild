"""M7: 多进程 Service 验收（需要 GPU + 模型）。

进程拓扑：

    Service
      ├─ tokenizer
      ├─ scheduler（加载模型）
      └─ detokenizer

运行：
    scripts/run_rebuild.sh tests/test_service.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from _model import MODEL_PATH
from minisgl.core import SamplingParams
from minisgl.engine import EngineConfig
from minisgl.server import Service

ROOT = Path(__file__).resolve().parents[1]
REF_TOKENS = ROOT / "oracle/out/hf.json"


def make_config() -> EngineConfig:
    return EngineConfig(
        model_path=MODEL_PATH,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        page_size=1,
        max_running_req=2,
        max_seq_len=16,
        num_pages=64,
        cuda_graph_max_bs=0,
    )


def test_service_generate() -> None:
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    with Service(
        MODEL_PATH, make_config(), startup_timeout=180
    ) as service:
        result = service.generate(
            hf["prompt"],
            SamplingParams(max_tokens=8),
        )[0]

        print(f"  text = {result['text']!r}")
        assert result["text"] == hf["text"]


def test_service_streaming() -> None:
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    with Service(
        MODEL_PATH, make_config(), startup_timeout=180
    ) as service:
        pieces = []
        for uid, piece, finished in service.generate_stream(
            hf["prompt"],
            SamplingParams(max_tokens=8),
        ):
            print(f"  uid={uid} piece={piece!r} finished={finished}")
            pieces.append(piece)

        text = "".join(pieces)
        assert text == hf["text"]


def test_service_two_prompts() -> None:
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    with Service(
        MODEL_PATH, make_config(), startup_timeout=180
    ) as service:
        results = service.generate(
            [hf["prompt"], hf["prompt"]],
            SamplingParams(max_tokens=4),
        )
        print(f"  results = {results}")
        assert len(results) == 2
        assert results[0]["text"] == results[1]["text"]
        assert results[0]["text"]


def main() -> None:
    test_service_generate()
    test_service_streaming()
    test_service_two_prompts()
    print("ALL PASS")


if __name__ == "__main__":
    main()
