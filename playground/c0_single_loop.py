#!/usr/bin/env python3
"""C0：最小的生成循环（真实后端）。

默认用 Qwen3-0.6B 真跑，能直接看到真实 token、prefill 耗时、decode 耗时。
`--backend fake` 用确定性假模型，只用于控制逻辑的快速单测。

对应原仓库：
- Request          <-> minisgl/core.py:Req
- backend.prefill  <-> Engine.forward_batch（prefill 阶段）
- backend.decode   <-> Engine.forward_batch（decode 阶段）
- run() 里的循环   <-> Scheduler.run_forever 的一步（这里简化成单请求）

运行：
    python3 playground/c0_single_loop.py
    python3 playground/c0_single_loop.py --backend fake
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

from backend import Backend, FakeBackend, HFBackend


@dataclass
class Request:
    uid: int
    prompt: list[int]
    max_new_tokens: int
    output: list[int] = field(default_factory=list)
    finished: bool = False

    @property
    def device_len(self) -> int:
        """prompt + 已生成的 token 数。"""
        return len(self.prompt) + len(self.output)


def run(req: Request, backend: Backend, trace: bool = True) -> tuple[float, list[float]]:
    """跑完一个请求，返回 (prefill 秒数, 每步 decode 秒数列表)。"""
    t0 = time.perf_counter()
    token, cache = backend.prefill(req.prompt)
    prefill_seconds = time.perf_counter() - t0

    req.output.append(token)
    if trace:
        print(
            f"prefill  | prompt_len={len(req.prompt):>3} "
            f"| first_token={token:>6} | {prefill_seconds * 1000:.1f} ms"
        )

    decode_seconds: list[float] = []
    while True:
        if len(req.output) >= req.max_new_tokens or token == backend.eos_token_id:
            req.finished = True
            break

        t0 = time.perf_counter()
        token, cache = backend.decode(token, cache)
        elapsed = time.perf_counter() - t0
        decode_seconds.append(elapsed)
        req.output.append(token)

        if trace:
            print(
                f"decode   | output_len={len(req.output):>2} "
                f"| token={token:>6} | {elapsed * 1000:.1f} ms"
            )

    return prefill_seconds, decode_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["hf", "fake"], default="hf")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.backend == "hf":
        backend: Backend = HFBackend(args.model)
        prompt_ids = backend.tokenizer.encode(args.prompt)
    else:
        backend = FakeBackend()
        prompt_ids = [ord(ch) % 100 for ch in args.prompt]

    req = Request(uid=0, prompt=prompt_ids, max_new_tokens=args.max_new_tokens)
    print(f"backend={args.backend}, prompt={args.prompt!r}, max_new_tokens={args.max_new_tokens}")

    prefill_s, decode_s = run(req, backend)

    if args.backend == "hf":
        text = backend.tokenizer.decode(req.output, skip_special_tokens=False)
        print(f"\noutput text: {text!r}")

    decode_ms = [t * 1000 for t in decode_s]
    print("\n==== 实测 ====")
    print(f"prompt tokens : {len(req.prompt)}")
    print(f"output tokens : {len(req.output)}")
    print(f"prefill       : {prefill_s * 1000:.1f} ms")
    if decode_ms:
        print(
            f"decode        : mean {sum(decode_ms) / len(decode_ms):.1f} ms, "
            f"min {min(decode_ms):.1f} ms, max {max(decode_ms):.1f} ms"
        )


if __name__ == "__main__":
    main()


# ---- 自己改一改 ----------------------------------------------------------
#
# 1. 加 EOS 终止：现在只在循环开头判断，改成 decode 后立即判断。
# 2. 加 max_seq_len 终止：device_len >= max_seq_len 时结束。
# 3. 对比 --backend hf 和 --backend fake 的耗时与输出，理解“控制逻辑一样，
#    只是后端不同”。
# 4. 想一想：prefill 一次算了 prompt_len 个 token，decode 每步只算 1 个，
#    为什么两者单步耗时差这么多？
