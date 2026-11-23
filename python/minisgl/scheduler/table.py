"""page_table 行号和 token_pool 管理（M8）。

page_table 的每一行描述"一条请求的 token 在 KV 池里的线性位置"：

    page_table[table_idx, i] = 第 i 个 token 的 K/V 存在哪个槽位

一条请求活着的时候独占一行；结束后把行号还给 TableManager。

TableManager 只管“行号”，页由 CacheManager 动态分配/共享/回收。
M8 的 token_pool 保存输入与采样 token，和页表共用同一套行号，
但不保存 KV 地址或 KV 数据。请求有 GPU 工作在途时不能提前归还行号。
"""

from __future__ import annotations

import torch


class TableManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._max_running_reqs = max_running_reqs
        # 用 list 当空闲行号池：allocate 从尾部取，free 放回去。
        self._free_slots = list(range(max_running_reqs))
        self.page_table = page_table
        # overlap scheduling 的 GPU token pool：
        # token_pool[row, pos] = 该请求第 pos 个 token（下一步的输入）
        # 形状和 page_table 一致，dummy 行也保留。
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)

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
