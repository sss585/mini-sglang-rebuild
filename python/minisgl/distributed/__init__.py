"""Tensor Parallel 的进程布局和集合通信。"""
# distributed 分发分配---切分平行
from .info import (
    DistributedInfo, distributed_context, get_distributed_info, set_distributed_info,
)
from .impl import all_gather, all_reduce, broadcast, validate_process_group

__all__ = [
    "DistributedInfo", "distributed_context", "get_distributed_info",
    "set_distributed_info", "all_gather", "all_reduce", "broadcast",
    "validate_process_group",
]
