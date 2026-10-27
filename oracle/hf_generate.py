#!/usr/bin/env python3
"""用 HuggingFace transformers 做 greedy 生成，作为参照。

    scripts/run_ref.sh oracle/hf_generate.py \
        --prompt "The capital of France is" --max-new-tokens 8

注意：这里用原始 prompt 的 tokens（不加 chat template），与原仓库
LLM.generate(str) 的行为对齐。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn", default="sdpa", help="sdpa | eager | flash_attention_2")
    parser.add_argument("--out", type=Path, default=Path("oracle/out/hf.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = getattr(torch, args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        attn_implementation=args.attn,
        device_map="cuda",
    )
    model.eval()

    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.cuda()
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    output_ids = output[0, input_ids.shape[1] :].tolist()
    result = {
        "backend": "hf",
        "model": args.model,
        "prompt": args.prompt,
        "input_ids": input_ids[0].tolist(),
        "output_ids": output_ids,
        "text": tokenizer.decode(output_ids, skip_special_tokens=False),
        "dtype": args.dtype,
        "attn": args.attn,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
