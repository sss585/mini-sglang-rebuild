"""TP 布局：每个进程对应一个 rank，默认 tp=1，无需初始化分布式。

这里只支持一个 TP 组（WORLD），没有 DP/PP 或多个 TP 子组。
上下文用于测试布局和构建模型；它不创建进程组，也不代表可以单进程跑 tp>1。
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class DistributedInfo:
    tp_size: int = 1
    tp_rank: int = 0

    def __post_init__(self):
        if self.tp_size < 1 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("要求 tp_size >= 1 且 0 <= tp_rank < tp_size")

    def local_heads(self, num_qo_heads: int, num_kv_heads: int) -> tuple[int, int]:
        """返回本 rank 的 Q/KV head 数，并验证 GQA 切分是否合法。

        KV heads 足够多时均分；少于 rank 数时按组复制同一个 KV head。
        例如 Q=16, KV=2, TP=4：各 rank 有 4 个 Q、1 个 KV，
        rank 0/1 共用 KV head 0，rank 2/3 共用 KV head 1（各存一份）。
        """
        if num_qo_heads < 1 or num_kv_heads < 1 or num_qo_heads % num_kv_heads:
            raise ValueError("Q heads 必须是 KV heads 的整数倍")
        if num_qo_heads % self.tp_size:
            raise ValueError("Q heads 必须能被 tp_size 整除")
        if num_kv_heads >= self.tp_size:
            if num_kv_heads % self.tp_size:
                raise ValueError("KV heads 必须能被 tp_size 整除")
            local_kv = num_kv_heads // self.tp_size
        else:
            if self.tp_size % num_kv_heads:
                raise ValueError("复制 KV 时 tp_size 必须是 KV heads 的整数倍")
            local_kv = 1
        return num_qo_heads // self.tp_size, local_kv


_INFO = DistributedInfo()


def get_distributed_info() -> DistributedInfo:
    return _INFO


def set_distributed_info(info: DistributedInfo) -> None:
    global _INFO
    _INFO = info


@contextmanager
def distributed_context(info: DistributedInfo):
    """临时切换构建布局，退出（包括异常退出）时恢复；不改变通信组。"""
    old = get_distributed_info()
    set_distributed_info(info)
    try:
        yield info
    finally:
        set_distributed_info(old)
