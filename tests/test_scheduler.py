"""M3/M4 总验收：批处理、prefill/decode、采样、chunked prefill。

覆盖：
1. 多请求一次 batch forward 的结果 == 逐条 forward；
2. greedy 输出与 M2/HF 完全一致（page_size=1 与 16）；
3. max_tokens 生效；
4. 命中 EOS 提前结束；
5. 同一 seed 下 temperature>0 可复现；
6. chunked prefill 与整段 prefill 输出一致；
7. 短请求不会被长请求无限拖后；
8. decode_first 策略确实让 decode 先跑。

运行（需要 GPU + 本地 Qwen3-0.6B）：
    scripts/run_rebuild.sh tests/test_scheduler.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from _model import MODEL_PATH, get_model
from minisgl.core import SamplingParams
from minisgl.engine import Engine
from minisgl.scheduler import Scheduler, SchedulerConfig

ROOT = Path(__file__).resolve().parents[1]
REF_LOGITS = ROOT / "oracle/out/hf_logits_bf16.npz"
REF_TOKENS = ROOT / "oracle/out/hf.json"


def new_engine(
    model,
    config,
    *,
    page_size: int = 1,
    max_running_req: int = 4,
    max_seq_len: int = 32,
) -> Engine:
    return Engine(
        model,
        config,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        page_size=page_size,
        max_running_req=max_running_req,
        max_seq_len=max_seq_len,
    )


def run_one(
    model,
    config,
    prompt: torch.Tensor,
    *,
    params: SamplingParams,
    page_size: int = 1,
    eos_token_id: int | None = None,
    max_extend_tokens: int = 8192,
    max_seq_len: int = 32,
) -> list[int]:
    """用一个新的 Engine + Scheduler 跑单条请求。"""
    engine = new_engine(
        model,
        config,
        page_size=page_size,
        max_running_req=1,
        max_seq_len=max_seq_len,
    )
    scheduler = Scheduler(
        engine,
        max_extend_tokens=max_extend_tokens,
        eos_token_id=eos_token_id,
    )
    uid = scheduler.add_request(prompt, params)
    return scheduler.run()[uid]


def load_prompt() -> torch.Tensor:
    data = np.load(REF_LOGITS)
    return torch.from_numpy(data["input_ids"]).long()


def test_batch_equals_single() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()

    # 三条长度不同的请求：5 / 7 / 3 个 token。
    prompts = [
        prompt,
        torch.cat([prompt, torch.tensor([576, 6722])]),
        prompt[:3],
    ]
    max_tokens = 5

    engine = new_engine(
        model, config, page_size=1, max_running_req=4, max_seq_len=16
    )
    scheduler = Scheduler(engine)
    uids = [
        scheduler.add_request(
            p, SamplingParams(max_tokens=max_tokens), uid=i
        )
        for i, p in enumerate(prompts)
    ]
    batch_outputs = scheduler.run()

    for i, p in enumerate(prompts):
        batch = batch_outputs[uids[i]]
        single = run_one(
            model,
            config,
            p,
            params=SamplingParams(max_tokens=max_tokens),
            max_seq_len=16,
        )
        print(f"  req {i}: batch={batch} single={single}")
        assert batch == single, (i, batch, single)
        assert len(batch) == max_tokens


def test_greedy_matches_m2_and_hf() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    ours_1 = run_one(
        model, config, prompt, params=SamplingParams(max_tokens=8), page_size=1
    )
    ours_16 = run_one(
        model, config, prompt, params=SamplingParams(max_tokens=8), page_size=16
    )

    print(f"  page_size=1  = {ours_1}")
    print(f"  page_size=16 = {ours_16}")
    print(f"  hf           = {hf['output_ids']}")
    assert ours_1 == hf["output_ids"]
    assert ours_16 == hf["output_ids"]


def test_eos_stops_early() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()

    # 先看 greedy 的第一个 token 是什么，再把它设为 EOS。
    first = run_one(
        model, config, prompt, params=SamplingParams(max_tokens=2)
    )[0]
    stopped = run_one(
        model,
        config,
        prompt,
        params=SamplingParams(max_tokens=8),
        eos_token_id=first,
    )

    print(f"  eos={first}, output={stopped}")
    assert stopped == [first]


def test_sampling_is_reproducible_with_seed() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()
    params = SamplingParams(
        temperature=0.8, top_k=50, top_p=0.9, max_tokens=4
    )

    torch.manual_seed(2024)
    first = run_one(model, config, prompt, params=params)
    torch.manual_seed(2024)
    second = run_one(model, config, prompt, params=params)

    print(f"  seed=2024 -> {first}")
    assert first == second


def test_chunked_prefill_steps() -> None:
    """预算 2、prompt 5 个 token -> 2 + 2 + 1，前三步只有最后一步出 token。"""
    model, config, _ = get_model()
    prompt = load_prompt()

    engine = new_engine(model, config, max_running_req=1, max_seq_len=32)
    scheduler = Scheduler(engine, max_extend_tokens=2)
    uid = scheduler.add_request(prompt, SamplingParams(max_tokens=4))

    assert scheduler.run_step() == []   # 第 1 块：token 0..1
    assert scheduler.run_step() == []   # 第 2 块：token 2..3
    final_prefill = scheduler.run_step()
    assert final_prefill is not None
    assert len(final_prefill) == 1      # 最后一块才采样第一个 token
    assert final_prefill[0][0] == uid

    rest = scheduler.run()[uid]
    tokens = [final_prefill[0][1]] + rest
    print(f"  chunked tokens = {tokens}")
    assert len(tokens) == 4


def test_chunked_prefill_matches_unchunked() -> None:
    model, config, _ = get_model()
    prompt = load_prompt()
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    unchunked = run_one(
        model,
        config,
        prompt,
        params=SamplingParams(max_tokens=8),
        max_extend_tokens=8192,
    )
    chunked = run_one(
        model,
        config,
        prompt,
        params=SamplingParams(max_tokens=8),
        max_extend_tokens=2,
    )

    print(f"  unchunked = {unchunked}")
    print(f"  chunked   = {chunked}")
    assert chunked == unchunked == hf["output_ids"]


def test_short_request_not_starved() -> None:
    """长 prompt 被分块；短请求最多等长 prompt 的块数，不会被无限拖后。"""
    model, config, _ = get_model()
    long_prompt = torch.cat([load_prompt(), torch.arange(100, 115)])  # 20 token
    short_prompt = load_prompt()[:3]                                   # 3 token

    engine = new_engine(model, config, max_running_req=4, max_seq_len=32)
    scheduler = Scheduler(engine, max_extend_tokens=4)
    long_uid = scheduler.add_request(long_prompt, SamplingParams(max_tokens=1))
    short_uid = scheduler.add_request(short_prompt, SamplingParams(max_tokens=1))

    short_first = None
    short_finished = None
    for step in range(50):
        results = scheduler.run_step()
        assert results is not None
        for uid, _token, finished in results:
            if uid == short_uid:
                if short_first is None:
                    short_first = step
                if finished:
                    short_finished = step
        if not scheduler.runnable:
            break
    else:
        raise AssertionError("请求没有在 50 步内完成")

    print(
        f"  long_uid={long_uid}, short_uid={short_uid}, "
        f"short_first={short_first}, short_finished={short_finished}"
    )
    assert short_first is not None and short_finished is not None
    # 20 token / 预算 4 = 5 块；短请求最多等到第 5 步（0 基）。
    assert short_first <= 5, short_first


def test_decode_first_schedules_decode_before_prefill() -> None:
    model, config, _ = get_model()
    long_prompt = torch.cat([load_prompt(), torch.arange(100, 115)])
    short_prompt = load_prompt()[:3]

    engine = new_engine(model, config, max_running_req=4, max_seq_len=32)
    scheduler = Scheduler(
        engine,
        SchedulerConfig(max_extend_tokens=4, decode_first=True),
    )
    short_uid = scheduler.add_request(
        short_prompt, SamplingParams(max_tokens=4)
    )

    first = scheduler.run_step()
    assert first is not None and [uid for uid, _, _ in first] == [short_uid]

    long_uid = scheduler.add_request(long_prompt, SamplingParams(max_tokens=1))
    second = scheduler.run_step()
    assert second is not None

    # decode_first=True：先让 short 继续 decode，而不是先 prefill long。
    assert [uid for uid, _, _ in second] == [short_uid], second
    assert long_uid not in {uid for uid, _, _ in second}


def test_model_path_exists() -> None:
    # 早失败：路径不对时给出清晰提示，而不是在加载权重时炸掉。
    assert Path(MODEL_PATH).exists(), MODEL_PATH


def main() -> None:
    test_model_path_exists()
    test_batch_equals_single()
    test_greedy_matches_m2_and_hf()
    test_eos_stops_early()
    test_sampling_is_reproducible_with_seed()
    test_chunked_prefill_steps()
    test_chunked_prefill_matches_unchunked()
    test_short_request_not_starved()
    test_decode_first_schedules_decode_before_prefill()
    print("ALL PASS")


if __name__ == "__main__":
    main()
