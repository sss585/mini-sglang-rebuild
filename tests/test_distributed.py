"""M9：单 rank 恒等路径、真实 Gloo 进程组和多 rank 集合通信。"""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.multiprocessing as mp

from minisgl.distributed import (
    DistributedInfo, all_gather, all_reduce, broadcast,
    distributed_context, get_distributed_info,
)
from minisgl.utils.mp import destroy_distributed, init_distributed


def check_rejected(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return
    raise AssertionError("应当拒绝无效配置")


def test_info_and_identity():
    assert get_distributed_info() == DistributedInfo()
    for size, rank in ((0, 0), (2, 2), (2, -1)):
        check_rejected(lambda: DistributedInfo(tp_size=size, tp_rank=rank))
    x = torch.tensor([[1., 2.]])
    assert all_reduce(x) is x
    assert all_gather(x) is x
    assert broadcast(x) is x
    with distributed_context(DistributedInfo(tp_size=2, tp_rank=1)):
        assert get_distributed_info().tp_rank == 1
        check_rejected(lambda: all_reduce(x), RuntimeError)
    assert get_distributed_info().tp_size == 1


def comm_worker(rank, size, rendezvous):
    torch.set_num_threads(1)
    info = DistributedInfo(tp_size=size, tp_rank=rank)
    init_distributed(info, init_method=rendezvous, backend="gloo")
    try:
        assert get_distributed_info() == info
        value = all_reduce(torch.tensor([float(rank + 1)]))
        assert value.item() == size * (size + 1) / 2
        x = torch.full((2, 1), float(rank))
        result = all_gather(x, dim=-1)
        assert torch.equal(result, torch.arange(size).float().expand(2, size))
        assert broadcast(torch.tensor([rank + 7]), src=0).item() == 7
    finally:
        destroy_distributed()
    assert get_distributed_info() == DistributedInfo()


def main():
    test_info_and_identity()
    with tempfile.TemporaryDirectory() as folder:
        for size in (1, 2):
            rendezvous = Path(folder, f"comm-{size}").as_uri()
            mp.spawn(comm_worker, args=(size, rendezvous), nprocs=size, join=True)
    print("ALL PASS: identity / Gloo world_size=1,2")


if __name__ == "__main__":
    main()
