#!/usr/bin/env python3
"""用原仓库 mini-sglang 做 greedy 生成，作为系统行为参照。

    scripts/run_ref.sh oracle/original_generate.py \
        --prompt "The capital of France is" --max-new-tokens 8 \
        --memory-ratio 0.5 --cuda-graph-max-bs 0

注意：必须通过 scripts/run_ref.sh 运行，确保 import 到的是原仓库。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--memory-ratio", type=float, default=0.5)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=0)
    parser.add_argument("--max-running-req", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("oracle/out/original.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 延迟 import：让 --help 不加载 CUDA 环境
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    input_ids = tokenizer.encode(args.prompt)

    init_start = time.perf_counter()
    llm = LLM(
        args.model,
        dtype=getattr(torch, args.dtype),
        memory_ratio=args.memory_ratio,
        cuda_graph_max_bs=args.cuda_graph_max_bs,
        max_running_req=args.max_running_req,
    )
    init_seconds = time.perf_counter() - init_start

    sampling = SamplingParams(
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=args.max_new_tokens,
    )

    gen_start = time.perf_counter()
    result = llm.generate([input_ids], sampling)[0]
    gen_seconds = time.perf_counter() - gen_start

    output_ids = result["token_ids"]
    payload = {
        "backend": "original",
        "model": args.model,
        "prompt": args.prompt,
        "input_ids": input_ids,
        "output_ids": output_ids,
        "text": tokenizer.decode(output_ids, skip_special_tokens=False),
        "dtype": args.dtype,
        "memory_ratio": args.memory_ratio,
        "cuda_graph_max_bs": args.cuda_graph_max_bs,
        "init_seconds": round(init_seconds, 3),
        "generate_seconds": round(gen_seconds, 3),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out} (init {init_seconds:.2f}s, generate {gen_seconds:.2f}s)")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
