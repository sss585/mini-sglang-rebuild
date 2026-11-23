"""M8：异步 Engine 必须保护跨 stream 输入，不能依赖调用方保留 Batch。"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from minisgl.core import Batch, Req, get_global_ctx
from minisgl.engine import BatchSamplingArgs, Engine


class EchoModel:
    """最小计算模型：选择 input_ids 指定的 token，隔离跨 stream 生命周期。"""

    def __init__(self, device: torch.device) -> None:
        self.vocab = torch.arange(8, device=device)

    def __call__(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        return (self.vocab[None, :] == batch.input_ids[:, None]).float()


def make_batch(engine: Engine) -> Batch:
    req = Req(input_ids=torch.tensor([3]), table_idx=0, cached_len=0)
    batch = Batch([req], "decode")
    batch.input_ids = torch.tensor([3], device=engine.device)
    batch.positions = torch.tensor([0], device=engine.device)
    batch.out_loc = torch.tensor([0], dtype=torch.int32, device=engine.device)
    engine.ctx.attn_backend.prepare_metadata(batch)
    return batch


def test_async_inputs_survive_caller_releasing_batch() -> None:
    device = torch.device("cuda:0")
    config = SimpleNamespace(
        num_kv_heads=1, num_layers=1, head_dim=2, vocab_size=8
    )
    engine = Engine(
        EchoModel(device), config, device=device, dtype=torch.float32,
        max_running_req=1, max_seq_len=8,
    )
    args = BatchSamplingArgs(temperatures=None)
    for _ in range(3):
        engine.forward_batch(make_batch(engine), args)

    for _ in range(3):
        batch = make_batch(engine)
        # 模拟异步接口返回后 GPU 还没来得及读取输入。
        with torch.cuda.stream(engine.stream):
            torch.cuda._sleep(500_000_000)
        output = engine.forward_batch_async(batch, args)
        del batch

        # 默认 stream 申请相同尺寸的显存，逼 allocator 复用已释放的输入。
        churn = [torch.full((1,), 6, device=device, dtype=torch.long) for _ in range(30)]
        assert output.copy_done_event is not None
        output.copy_done_event.synchronize()
        assert output.next_tokens_cpu.tolist() == [3]
        del churn
    print("ALL PASS")


if __name__ == "__main__":
    test_async_inputs_survive_caller_releasing_batch()
