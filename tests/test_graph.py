"""M6: GraphRunner / GraphCaptureBuffer 的单元测试（不需要 GPU）。

当前 torch_ref 后端不支持 CUDA graph 捕获，所以这里验证：

1. batch size 分档规则；
2. 静态 buffer 的 copy_from / set_batch；
3. 后端不支持时 GraphRunner 自动关闭，padding 不改变真实请求。

运行：
    scripts/run_rebuild.sh tests/test_graph.py
"""

from __future__ import annotations

import torch

from minisgl.attention import TorchRefBackend
from minisgl.core import Batch, Req
from minisgl.engine.graph import (
    GraphCaptureBuffer,
    GraphRunner,
    _determine_cuda_graph_bs,
)


def make_req(uid: int = 0) -> Req:
    return Req(
        input_ids=torch.tensor([1]),
        table_idx=uid,
        cached_len=0,
        output_len=1,
        uid=uid,
    )


def test_determine_cuda_graph_bs() -> None:
    free_memory = 8 << 30

    assert _determine_cuda_graph_bs(None, 0, free_memory) == []
    assert _determine_cuda_graph_bs(None, 4, free_memory) == [1, 2, 4]
    assert _determine_cuda_graph_bs(None, 8, free_memory) == [1, 2, 4, 8]
    assert _determine_cuda_graph_bs([1, 4, 4], None, free_memory) == [1, 4]


def test_capture_buffer_copy_and_view() -> None:
    buffer = GraphCaptureBuffer.init(
        bs=4, vocab_size=10, device=torch.device("cpu"), dtype=torch.float32
    )

    req0, req1 = make_req(0), make_req(1)
    batch = Batch(reqs=[req0, req1], phase="decode")
    batch.padded_reqs = [req0, req1]  # 模拟 padding 到 2
    batch.input_ids = torch.tensor([11, 12])
    batch.positions = torch.tensor([5, 6])
    batch.out_loc = torch.tensor([7, 8], dtype=torch.int32)

    buffer.copy_from(batch)
    assert buffer.input_ids[:2].tolist() == [11, 12]
    assert buffer.positions[:2].tolist() == [5, 6]
    assert buffer.out_loc[:2].tolist() == [7, 8]

    # set_batch 让 batch 的字段指向 buffer 的切片
    buffer.set_batch(batch)
    assert batch.input_ids.data_ptr() == buffer.input_ids.data_ptr()
    assert batch.input_ids.shape == (2,)
    assert batch.out_loc.dtype == torch.int32


def test_graph_runner_disabled_for_torch_ref() -> None:
    req = make_req()
    runner = GraphRunner(
        stream=None,
        device=torch.device("cpu"),
        model=None,  # type: ignore[arg-type]
        attn_backend=TorchRefBackend(),
        cuda_graph_bs=None,
        cuda_graph_max_bs=8,
        free_memory=8 << 30,
        max_seq_len=16,
        vocab_size=10,
        dummy_req=req,
        dtype=torch.float32,
    )

    assert runner.max_graph_bs == 0
    assert runner.graph_map == {}
    assert "does not support" in runner.disabled_reason

    batch = Batch(reqs=[req], phase="decode")
    assert not runner.can_use_cuda_graph(batch)

    runner.pad_batch(batch)
    assert batch.padded_reqs == batch.reqs
    assert batch.padded_size == 1


def main() -> None:
    test_determine_cuda_graph_bs()
    test_capture_buffer_copy_and_view()
    test_graph_runner_disabled_for_torch_ref()
    print("ALL PASS")


if __name__ == "__main__":
    main()
