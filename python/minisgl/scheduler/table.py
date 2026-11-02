"""page_table 行号管理（M3）。

page_table 的每一行描述"一条请求的 token 在 KV 池里的线性位置"：

    page_table[table_idx, i] = 第 i 个 token 的 K/V 存在哪个槽位

一条请求活着的时候独占一行；结束后把行号还给 TableManager。

M3 只管"行号"，不管"页"：
- 行内位置在 Engine 初始化时就填好了（静态连续区域）；
- M5 的 CacheManager 才会真正按页分配/回收 KV 池。
"""

from __future__ import annotations

import torch


class TableManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._max_running_reqs = max_running_reqs
        # 用 list 当空闲行号池：allocate 从尾部取，free 放回去。
        self._free_slots = list(range(max_running_reqs))
        self.page_table = page_table

    @property
    def available_size(self) -> int:
        """还剩多少行可以分配给新请求。"""
        return len(self._free_slots)

    def allocate(self) -> int:
        """分配一个行号。调用前应检查 available_size > 0。"""
        return self._free_slots.pop()

    def free(self, slot: int) -> None:
        """请求结束后归还行号。"""
        self._free_slots.append(slot)


__all__ = ["TableManager"]
