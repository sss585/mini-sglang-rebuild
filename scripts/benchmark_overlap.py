"""M8：同步/overlap 的真实 decode 延迟对照（不包含加载和 prefill）。

运行：
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 scripts/run_rebuild.sh \
        scripts/benchmark_overlap.py --model-path <本地 snapshot>

同一模型依次跑两种调度；先 warmup，再交替测试并报告中位数。
使用 naive cache 排除前缀命中差异，不添加人工 sleep，不预设一定加速。
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch

from minisgl.core import SamplingParams
from minisgl.engine import Engine, EngineConfig
from minisgl.scheduler import Scheduler
from minisgl.tokenizer import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_tokens < 2 or args.repeats < 1:
        parser.error("batch-size/repeats 必须为正数，max-tokens 至少为 2")

    tokenizer = load_tokenizer(args.model_path)
    prompt = torch.tensor(tokenizer.encode("The capital of France is"))
    max_seq_len = len(prompt) + args.max_tokens + 1
    engine = Engine.from_config(EngineConfig(
        model_path=args.model_path,
        max_running_req=args.batch_size,
        max_seq_len=max_seq_len,
        num_pages=args.batch_size * max_seq_len,
        cuda_graph_max_bs=0,
    ))
    measurements: dict[str, list[float]] = {"sync": [], "overlap": []}
    reference = None

    def measure(mode: str) -> tuple[float, dict[int, list[int]]]:
        # 开关在 Scheduler 初始化时读取，不覆盖用户原来的环境设置。
        previous = os.environ.get("MINISGL_DISABLE_OVERLAP_SCHEDULING")
        os.environ["MINISGL_DISABLE_OVERLAP_SCHEDULING"] = (
            "1" if mode == "sync" else "0"
        )
        try:
            scheduler = Scheduler(engine, cache_type="naive")
        finally:
            if previous is None:
                os.environ.pop("MINISGL_DISABLE_OVERLAP_SCHEDULING", None)
            else:
                os.environ["MINISGL_DISABLE_OVERLAP_SCHEDULING"] = previous
        for _ in range(args.batch_size):
            scheduler.add_request(prompt, SamplingParams(
                max_tokens=args.max_tokens, ignore_eos=True
            ))

        # 先同步算完 prefill 和第一个 token；仅对余下 decode 计时。
        first = scheduler.run_step()
        assert first is not None and len(first) == args.batch_size
        torch.cuda.synchronize(engine.device)
        start = time.perf_counter()
        result = scheduler.run()
        torch.cuda.synchronize(engine.device)
        elapsed = time.perf_counter() - start
        scheduler.cache_manager.check_integrity()
        return elapsed, result

    # warmup 两种调度，并在每次测量后核对完整的 decode token。
    for mode in ("sync", "overlap"):
        _, result = measure(mode)
        if reference is None:
            reference = result
        assert result == reference, "同步/overlap 输出不一致"
    for repeat in range(args.repeats):
        order = ("sync", "overlap") if repeat % 2 == 0 else ("overlap", "sync")
        for mode in order:
            elapsed, result = measure(mode)
            assert result == reference, "测量期间生成结果发生变化"
            measurements[mode].append(elapsed)

    tokens = args.batch_size * (args.max_tokens - 1)
    for mode, samples in measurements.items():
        median = statistics.median(samples)
        print(f"{mode}: samples_ms={[round(t * 1000, 2) for t in samples]}")
        print(f"  median={median * 1000:.2f} ms, {tokens / median:.2f} token/s")
    speedup = (
        statistics.median(measurements["sync"])
        / statistics.median(measurements["overlap"])
    )
    print(f"speedup={speedup:.3f}x; greedy tokens MATCH")


if __name__ == "__main__":
    main()
