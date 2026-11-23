"""M8：用真实 Qwen3 对照同步/重叠调度，并验证结束后页与行能复用。"""

from __future__ import annotations

from unittest.mock import patch

import torch

from _model import get_model
from test_scheduler import load_prompt, new_engine
from minisgl.core import SamplingParams
from minisgl.scheduler import Scheduler


def test_overlap_matches_sync_and_drains_eos() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()
    outputs = []
    for disabled in ("1", "0"):
        with patch.dict("os.environ", {"MINISGL_DISABLE_OVERLAP_SCHEDULING": disabled}):
            engine = new_engine(
                model, config, page_size=4, max_running_req=2, max_seq_len=16
            )
            scheduler = Scheduler(engine, max_extend_tokens=2, eos_token_id=13)
        assert scheduler.overlap_enabled == (disabled == "0")

        # 两条相同的 prompt：一条遇到 EOS，另一条继续到长度上限。
        # 用小预算同时覆盖 chunked prefill。
        eos_uid = scheduler.add_request(prompt, SamplingParams(max_tokens=5))
        long_uid = scheduler.add_request(
            prompt, SamplingParams(max_tokens=5, ignore_eos=True)
        )
        result = scheduler.run()
        assert result[eos_uid] == [12095, 13]
        assert result[long_uid] == [12095, 13, 576, 6722, 315]
        assert not scheduler.runnable
        assert scheduler.table_manager.available_size == 2
        scheduler.cache_manager.check_integrity()
        outputs.append(result)

        # 再提交请求，确保流水线排空后同一页表行可以安全复用。
        uid = scheduler.add_request(prompt, SamplingParams(max_tokens=1))
        assert scheduler.run() == {uid: [12095]}
        scheduler.cache_manager.check_integrity()
    assert outputs[0] == outputs[1]


def test_run_step_still_returns_current_batch() -> None:
    model, config, _ = get_model()
    engine = new_engine(model, config)
    with patch.dict("os.environ", {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "0"}):
        scheduler = Scheduler(engine)
    uid = scheduler.add_request(load_prompt(), SamplingParams(max_tokens=1))
    assert scheduler.run_step() == [(uid, 12095, True)]
    assert not scheduler.runnable


def test_eos_on_first_token_at_page_boundary() -> None:
    """EOS 恰好在新页边界：多算一步占用的页也必须正确归还。"""
    model, config, device = get_model()
    prompt = load_prompt()[:4]
    # 独立运行得到本 prompt 的第一个 token，作为这个测试的 EOS。
    with patch.dict("os.environ", {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "1"}):
        engine = new_engine(model, config, page_size=4, max_running_req=1)
        sync = Scheduler(engine)
    uid = sync.add_request(prompt, SamplingParams(max_tokens=1))
    first = sync.run()[uid][0]

    with patch.dict("os.environ", {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "0"}):
        engine = new_engine(model, config, page_size=4, max_running_req=1)
        scheduler = Scheduler(engine, eos_token_id=first)
    for _ in range(4):
        uid = scheduler.add_request(prompt, SamplingParams(max_tokens=4))
        assert scheduler.run() == {uid: [first]}
        scheduler.cache_manager.check_integrity()
        assert scheduler.table_manager.available_size == 1
    torch.cuda.synchronize(device)


def test_async_batch_inputs_survive_allocator_reuse() -> None:
    """跨 stream 临时索引被释放后，不能被 allocator 提前复用。"""
    model, config, _ = get_model()
    prompt = load_prompt()
    with patch.dict("os.environ", {"MINISGL_DISABLE_OVERLAP_SCHEDULING": "0"}):
        engine = new_engine(model, config, max_running_req=1)
        scheduler = Scheduler(engine)
    for _ in range(6):
        uid = scheduler.add_request(prompt, SamplingParams(max_tokens=5))
        assert scheduler.run() == {uid: [12095, 13, 576, 6722, 315]}
        scheduler.cache_manager.check_integrity()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("test_overlap 需要 CUDA")
    test_run_step_still_returns_current_batch()
    test_overlap_matches_sync_and_drains_eos()
    test_eos_on_first_token_at_page_boundary()
    test_async_batch_inputs_survive_allocator_reuse()
    print("ALL PASS")


if __name__ == "__main__":
    main()
