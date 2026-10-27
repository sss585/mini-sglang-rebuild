#!/usr/bin/env python3
"""比较两个 greedy 生成结果（JSON）。

    python scripts/compare_tokens.py oracle/out/hf.json oracle/out/original.json \
        --model Qwen/Qwen3-0.6B

完全相同返回 0，否则返回 1。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--model", default=None, help="可选：用该 tokenizer 解码输出")
    args = parser.parse_args()

    left, right = load_json(args.left), load_json(args.right)
    ok = True

    for key in ("input_ids", "output_ids"):
        a = left.get(key, [])
        b = right.get(key, [])
        if a == b:
            print(f"{key:<11}: MATCH ({len(a)} tokens)")
            continue

        ok = False
        common = min(len(a), len(b))
        mismatch = next((i for i in range(common) if a[i] != b[i]), common)
        print(f"{key:<11}: MISMATCH at index {mismatch} (len {len(a)} vs {len(b)})")
        lo, hi = max(0, mismatch - 3), mismatch + 5
        print(f"  left : ... {a[lo:hi]}")
        print(f"  right: ... {b[lo:hi]}")

    if args.model:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            print("(跳过文本解码：当前 Python 没有 transformers；请用 scripts/run_ref.sh 运行本脚本)")
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            print("-" * 68)
            print(f"left  output text: {tokenizer.decode(left.get('output_ids', []))!r}")
            print(f"right output text: {tokenizer.decode(right.get('output_ids', []))!r}")

    print("-" * 68)
    print("RESULT:", "MATCH" if ok else "DIFF")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
