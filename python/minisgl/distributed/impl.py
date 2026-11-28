"""集合通信的最小包装：tp=1 原样返回，tp>1 必须有匹配的 WORLD 进程组。

all-reduce 是逐元素求和（不是拼接）；all-gather 是收集各 rank 的分片并拼接。
这里使用同步 API：返回后后续张量操作可依赖结果；CUDA 后端仍遵循当前 stream。
"""
from __future__ import annotations

import torch
import torch.distributed as dist

from .info import DistributedInfo, get_distributed_info


def validate_process_group(info: DistributedInfo | None = None) -> None:
    info = info or get_distributed_info()
    if not dist.is_initialized():
        if info.tp_size > 1:
            raise RuntimeError("tp>1 必须先 init_distributed 建立进程组")
        return
    if dist.get_world_size() != info.tp_size or dist.get_rank() != info.tp_rank:
        raise RuntimeError("DistributedInfo 与已初始化的 WORLD 进程组不匹配")


def all_reduce(x: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """原地求和（或指定 MIN/MAX），返回 x，便于接进 forward。"""
    validate_process_group()
    if get_distributed_info().tp_size > 1:
        dist.all_reduce(x, op=op)
    return x


def all_gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """各 rank 必须提供同形状张量；结果按 rank 0,1,... 排列。"""
    validate_process_group()
    size = get_distributed_info().tp_size
    if size == 1:
        return x
    parts = [torch.empty_like(x) for _ in range(size)]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts, dim=dim)


def broadcast(x: torch.Tensor, src: int = 0) -> torch.Tensor:
    """让所有 rank 使用 src 的值，例如 rank 0 采样出的 token。"""
    validate_process_group()
    if get_distributed_info().tp_size > 1:
        dist.broadcast(x, src=src)
    return x
