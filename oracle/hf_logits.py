#!/usr/bin/env python3
"""保存 HF 的参照 logits，供 M1 对齐使用。

    scripts/run_ref.sh oracle/hf_logits.py \
        --prompt "The capital of France is" --dtype float32

输出 `oracle/out/hf_logits.npz`：
    input_ids   [seq_len]
    logits_last [vocab]     最后一个位置的 logits（float32）
    top_ids     [10]        最后一个位置 top-10 token id
    top_values  [10]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="float32")
    parser.add_argument("--attn", default="sdpa", help="sdpa | eager")
    parser.add_argument("--out", type=Path, default=Path("oracle/out/hf_logits.npz"))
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
        logits = model(input_ids).logits[0, -1].float().cpu()

    top_values, top_ids = torch.topk(logits, k=10)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        input_ids=input_ids[0].cpu().numpy(),
        logits_last=logits.numpy(),
        top_ids=top_ids.numpy(),
        top_values=top_values.numpy(),
    )

    print(f"wrote {args.out}")
    print("top-10 tokens:")
    for token_id, value in zip(top_ids.tolist(), top_values.tolist()):
        print(f"  {token_id:>6}  {tokenizer.decode([token_id])!r:<20}  {value:.4f}")


if __name__ == "__main__":
    main()
