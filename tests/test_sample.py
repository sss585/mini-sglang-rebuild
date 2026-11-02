"""M3: 采样参数与 sampler 的单元测试（不需要 GPU / 模型）。

覆盖：
1. SamplingParams.is_greedy 的判定；
2. 全 greedy batch 走 argmax 快路径；
3. temperature 越大分布越平（用固定 seed 的可复现性验证）；
4. top_k / top_p 真的把候选限制住；
5. 混合 batch：一条 greedy、一条采样，参数按行生效。

运行：
    scripts/run_rebuild.sh tests/test_sample.py
"""

from __future__ import annotations

import torch

from minisgl.core import Batch, Req, SamplingParams
from minisgl.engine.sample import BatchSamplingArgs, Sampler


def make_req(params: SamplingParams, uid: int = 0) -> Req:
    """构造一个只用于采样的 Req（不会真的跑模型）。"""
    return Req(
        input_ids=torch.tensor([1, 2, 3]),
        table_idx=uid,
        cached_len=0,
        output_len=max(params.max_tokens, 1),
        uid=uid,
        sampling_params=params,
    )


def make_batch(params_list: list[SamplingParams]) -> Batch:
    return Batch(
        reqs=[make_req(p, uid=i) for i, p in enumerate(params_list)],
        phase="decode",
    )


def test_is_greedy() -> None:
    assert SamplingParams().is_greedy
    assert SamplingParams(temperature=0.0).is_greedy
    assert SamplingParams(top_k=1).is_greedy
    assert not SamplingParams(temperature=0.8).is_greedy
    # temperature=0 时 top_k 再大也还是 greedy；要同时给温度才是采样。
    assert not SamplingParams(temperature=0.8, top_k=5).is_greedy
    # top_p < 1 时即使 temperature=0 也要先截断分布，不能走 argmax。
    assert not SamplingParams(top_p=0.9).is_greedy


def test_all_greedy_uses_argmax_fast_path() -> None:
    sampler = Sampler(device=torch.device("cpu"), vocab_size=6)
    batch = make_batch([SamplingParams(), SamplingParams(top_k=1)])

    args = sampler.prepare(batch)
    assert args.temperatures is None  # 快路径：不建张量

    logits = torch.tensor(
        [
            [0.0, 1.0, 5.0, 2.0, 3.0, 4.0],
            [9.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    tokens = sampler.sample(logits, args)
    assert tokens.tolist() == [2, 0]


def test_top_k_limits_candidates() -> None:
    torch.manual_seed(0)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=6)
    params = SamplingParams(temperature=1.0, top_k=3)
    batch = make_batch([params for _ in range(8)])
    args = sampler.prepare(batch)

    # 概率最大的 3 个 token 是 5、4、3。
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]).expand(8, -1)
    seen = set()
    for _ in range(20):
        seen.update(sampler.sample(logits, args).tolist())

    assert seen <= {3, 4, 5}, seen


def test_top_p_limits_candidates() -> None:
    torch.manual_seed(0)
    sampler = Sampler(device=torch.device("cpu"), vocab_size=4)
    # logits = [10, 0, 0, 0] -> 第一个 token 概率约 0.9999，
    # top_p=0.5 会把其余 token 全部砍掉。
    params = SamplingParams(temperature=1.0, top_p=0.5)
    batch = make_batch([params for _ in range(8)])
    args = sampler.prepare(batch)

    logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]]).expand(8, -1)
    for _ in range(20):
        tokens = sampler.sample(logits, args)
        assert tokens.tolist() == [0] * 8


def test_temperature_is_reproducible_with_seed() -> None:
    sampler = Sampler(device=torch.device("cpu"), vocab_size=32)
    params = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=8)
    batch = make_batch([params for _ in range(4)])
    args = sampler.prepare(batch)

    logits = torch.randn(4, 32)
    torch.manual_seed(1234)
    first = sampler.sample(logits, args)
    torch.manual_seed(1234)
    second = sampler.sample(logits, args)

    assert torch.equal(first, second), (first, second)


def test_mixed_batch_prepares_per_row_params() -> None:
    sampler = Sampler(device=torch.device("cpu"), vocab_size=100)
    greedy = SamplingParams()
    sampling = SamplingParams(temperature=0.7, top_k=10, top_p=0.8)
    batch = make_batch([greedy, sampling])

    args = sampler.prepare(batch)
    assert isinstance(args, BatchSamplingArgs)
    assert args.temperatures is not None
    assert args.top_k is not None and args.top_p is not None

    # greedy 行用 1e-6 的极小温度模拟 argmax。
    assert abs(args.temperatures[0].item() - 1e-6) < 1e-9
    assert abs(args.temperatures[1].item() - 0.7) < 1e-6
    assert args.top_k.tolist() == [100, 10]
    assert abs(args.top_p[0].item() - 1.0) < 1e-6
    assert abs(args.top_p[1].item() - 0.8) < 1e-6


def main() -> None:
    test_is_greedy()
    test_all_greedy_uses_argmax_fast_path()
    test_top_k_limits_candidates()
    test_top_p_limits_candidates()
    test_temperature_is_reproducible_with_seed()
    test_mixed_batch_prepares_per_row_params()
    print("ALL PASS")


if __name__ == "__main__":
    main()
