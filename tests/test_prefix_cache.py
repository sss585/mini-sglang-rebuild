"""M5 总验收：Radix cache 的前缀复用与淘汰（需要 GPU + 模型）。

覆盖：
1. 相同 prompt 的第二个请求命中前缀，输出与单独运行一致；
2. 共享前缀、不同后缀的请求命中前缀；
3. page_size=16 时按页命中；
4. 容量不够时触发淘汰，系统不崩溃、输出正确；
5. radix 与 naive（不复用）输出一致。

运行：
    scripts/run_rebuild.sh tests/test_prefix_cache.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from _model import get_model
from minisgl.core import SamplingParams
from minisgl.engine import Engine
from minisgl.scheduler import Scheduler, SchedulerConfig
from minisgl.scheduler.utils import PendingReq

ROOT = Path(__file__).resolve().parents[1]
REF_LOGITS = ROOT / "oracle/out/hf_logits_bf16.npz"
REF_TOKENS = ROOT / "oracle/out/hf.json"


def make_engine(
    model,
    config,
    *,
    page_size: int = 1,
    max_running_req: int = 2,
    max_seq_len: int = 32,
    num_pages: int | None = None,
) -> Engine:
    return Engine(
        model,
        config,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        page_size=page_size,
        max_running_req=max_running_req,
        max_seq_len=max_seq_len,
        num_pages=num_pages,
    )


def load_prompt() -> torch.Tensor:
    data = np.load(REF_LOGITS)
    return torch.from_numpy(data["input_ids"]).long()


def run_prompt(
    model,
    config,
    prompt: torch.Tensor,
    *,
    max_tokens: int,
    scheduler: Scheduler | None = None,
    **engine_kwargs,
) -> list[int]:
    """跑一条请求；可以复用已有 scheduler，也可以用新 engine 单独跑。"""
    if scheduler is None:
        engine = make_engine(model, config, **engine_kwargs)
        scheduler = Scheduler(engine, SchedulerConfig(cache_type="radix"))

    uid = scheduler.add_request(prompt, SamplingParams(max_tokens=max_tokens))
    return scheduler.run()[uid]


def test_same_prompt_reuses_prefix() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    engine = make_engine(model, config, num_pages=64)
    scheduler = Scheduler(engine, SchedulerConfig(cache_type="radix"))

    # 第一条请求把 prompt 前缀写进缓存
    first = run_prompt(
        model, config, prompt, max_tokens=2, scheduler=scheduler
    )
    assert len(first) == 2

    # 第二条请求在调度前应该能匹配到前缀
    pending = PendingReq(
        uid=99,
        input_ids=prompt,
        sampling_params=SamplingParams(max_tokens=8),
    )
    match = scheduler.cache_manager.match_req(pending).cuda_handle
    print(f"  reused cached_len = {match.cached_len}")
    # page_size=1，且最后一个 prompt token 不参与匹配
    assert match.cached_len >= 4

    second = run_prompt(
        model, config, prompt, max_tokens=8, scheduler=scheduler
    )
    standalone = run_prompt(
        model,
        config,
        prompt,
        max_tokens=8,
        page_size=1,
        num_pages=64,
    )

    print(f"  reused    = {second}")
    print(f"  standalone= {standalone}")
    assert second == standalone == hf["output_ids"]
    scheduler.cache_manager.check_integrity()


def test_shared_prefix_different_suffix() -> None:
    model, config, _ = get_model()
    base = load_prompt()  # 5 token

    prompt_a = torch.cat([base, torch.tensor([100, 101])])
    prompt_b = torch.cat([base, torch.tensor([200, 201])])

    engine = make_engine(model, config, num_pages=64, max_seq_len=32)
    scheduler = Scheduler(engine, SchedulerConfig(cache_type="radix"))

    run_prompt(model, config, prompt_a, max_tokens=3, scheduler=scheduler)

    pending = PendingReq(
        uid=99,
        input_ids=prompt_b,
        sampling_params=SamplingParams(max_tokens=3),
    )
    match = scheduler.cache_manager.match_req(pending).cuda_handle
    print(f"  shared cached_len = {match.cached_len}")
    assert match.cached_len >= 5   # base 的 5 个 token 共享

    reused = run_prompt(
        model, config, prompt_b, max_tokens=3, scheduler=scheduler
    )
    standalone = run_prompt(
        model,
        config,
        prompt_b,
        max_tokens=3,
        num_pages=64,
        max_seq_len=32,
    )
    print(f"  reused    = {reused}")
    print(f"  standalone= {standalone}")
    assert reused == standalone
    scheduler.cache_manager.check_integrity()


def test_page_size_16_prefix_reuse() -> None:
    model, config, _ = get_model()
    # 24 token，page_size=16 -> 只能命中前 16 个
    prompt = torch.arange(1000, 1024).long()

    engine = make_engine(
        model,
        config,
        page_size=16,
        max_running_req=2,
        max_seq_len=48,
        num_pages=16,
    )
    scheduler = Scheduler(engine, SchedulerConfig(cache_type="radix"))

    run_prompt(model, config, prompt, max_tokens=1, scheduler=scheduler)

    pending = PendingReq(
        uid=99,
        input_ids=prompt,
        sampling_params=SamplingParams(max_tokens=4),
    )
    match = scheduler.cache_manager.match_req(pending).cuda_handle
    print(f"  page_size=16 cached_len = {match.cached_len}")
    assert match.cached_len == 16

    reused = run_prompt(
        model, config, prompt, max_tokens=4, scheduler=scheduler
    )
    standalone = run_prompt(
        model,
        config,
        prompt,
        max_tokens=4,
        page_size=16,
        max_running_req=2,
        max_seq_len=48,
        num_pages=16,
    )
    print(f"  reused    = {reused}")
    print(f"  standalone= {standalone}")
    assert reused == standalone
    scheduler.cache_manager.check_integrity()


def test_eviction_keeps_correctness() -> None:
    model, config, _ = get_model()
    prompt_a = torch.arange(1000, 1005).long()   # 5 token
    prompt_b = torch.arange(2000, 2008).long()   # 8 token，与 A 无共享前缀

    engine = make_engine(
        model, config, page_size=1, max_seq_len=16, num_pages=12
    )
    scheduler = Scheduler(engine, SchedulerConfig(cache_type="radix"))

    # A 跑完，占 6 个 token 的缓存（prompt 5 + 生成 1）
    run_prompt(model, config, prompt_a, max_tokens=1, scheduler=scheduler)

    # B 需要 9 个 token，空闲不够 -> 触发淘汰
    reused = run_prompt(
        model, config, prompt_b, max_tokens=1, scheduler=scheduler
    )
    standalone = run_prompt(
        model,
        config,
        prompt_b,
        max_tokens=1,
        page_size=1,
        max_seq_len=16,
        num_pages=12,
    )
    print(f"  after eviction = {reused}")
    print(f"  standalone     = {standalone}")
    assert reused == standalone
    scheduler.cache_manager.check_integrity()

    # A 的前缀应该已经被淘汰
    pending_a = PendingReq(
        uid=99,
        input_ids=prompt_a,
        sampling_params=SamplingParams(max_tokens=1),
    )
    match_a = scheduler.cache_manager.match_req(pending_a).cuda_handle
    print(f"  A after eviction cached_len = {match_a.cached_len}")
    assert match_a.cached_len == 0


def test_radix_matches_naive() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()

    radix_engine = make_engine(model, config, num_pages=64)
    radix_sched = Scheduler(
        radix_engine, SchedulerConfig(cache_type="radix")
    )
    radix = run_prompt(
        model, config, prompt, max_tokens=4, scheduler=radix_sched
    )

    naive_engine = make_engine(model, config, num_pages=64)
    naive_sched = Scheduler(
        naive_engine, SchedulerConfig(cache_type="naive")
    )
    naive = run_prompt(
        model, config, prompt, max_tokens=4, scheduler=naive_sched
    )

    print(f"  radix = {radix}")
    print(f"  naive = {naive}")
    assert radix == naive


def main() -> None:
    test_same_prompt_reuses_prefix()
    test_shared_prefix_different_suffix()
    test_page_size_16_prefix_reuse()
    test_eviction_keeps_correctness()
    test_radix_matches_naive()
    print("ALL PASS")


if __name__ == "__main__":
    main()
