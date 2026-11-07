"""CacheManager：KV 页分配 + 前缀缓存交互（M5）。

它连接三样东西：

    Radix tree       —— 记录"哪些 token 前缀已经在池里"
    空闲页表         —— 记录"池子里哪些页还没人用"
    page_table       —— 记录"每条请求的每个 token 用哪一页"

一次请求的生命周期
==================

    1. match_req(pending)
         在 radix tree 里找最长前缀，得到 cached_len 和一批共享页。

    2. lock(handle)
         锁住这些页，防止使用期间被淘汰。

    3. allocate_paged(batch.reqs)
         为 [cached_len, device_len) 的新 token 分配新页，
         写进 page_table。

    4. cache_req(req, finished=False)
         prefill 完后，把新算的前缀插入 radix tree；
         重复页释放回空闲池，尾部不满一页的页保留给请求继续用。

    5. cache_req(req, finished=True)
         请求结束时，把最后一段也插入缓存，释放尾部页。

页的表示
========

`free_slots` 里存的是**页起始线性位置**，例如 page_size=4：

    [0, 4, 8, 12, ...]

一个页覆盖 [start, start+page_size) 这些 token 槽位。
和 page_table 里的值保持同一套线性坐标。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import torch

from minisgl.kvcache import (
    BaseCacheHandle,
    MatchResult,
    create_prefix_cache,
)

if TYPE_CHECKING:
    from minisgl.core import Req

    from .utils import PendingReq


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b #全包含页数


class CacheManager:
    def __init__(
        self,
        num_pages: int,
        page_size: int,
        page_table: torch.Tensor,
        cache_type: str = "radix",
    ) -> None:
        self.device = page_table.device
        self.page_size = page_size
        self.num_pages = num_pages
        self.page_table = page_table

        # 每个元素是一页的起始线性位置
        self.free_slots = (
            torch.arange(num_pages, dtype=torch.int32, device=self.device)
            * page_size#a range  构造等差数列序列*size----构建缓存总表
        )
        self.prefix_cache = create_prefix_cache(
            self.device, cache_type, page_size
        )#构建radixtree

    # ------------------------------------------------------------------
    # 前缀匹配 / 锁
    # ------------------------------------------------------------------
    def match_req(self, req: PendingReq) -> MatchResult:
        """匹配请求的最长已缓存前缀。

        故意排除最后一个 prompt token：
        如果整段 prompt 都命中，extend_len 就是 0，
        模型没有 query 可以算，也就采不出第一个 token。
        所以至少让最后一个 token 重新算一遍。
        """
        assert req.input_len > 0
        return self.prefix_cache.match_prefix(req.input_ids[: req.input_len - 1])

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    @property
    def available_size(self) -> int:
        """还能用的 token 数 = 可淘汰的缓存 + 完全空闲的页。"""
        return (
            self.prefix_cache.size_info.evictable_size
            + len(self.free_slots) * self.page_size
        )

    # ------------------------------------------------------------------
    # 页分配
    # ------------------------------------------------------------------
    def allocate_paged(self, reqs: List[Req]) -> None:
        """为一批请求的新 token 分配页，并写 page_table。

        对每条请求，只需要覆盖 [cached_len, device_len)：
        cached_len 之前的部分要么来自前缀缓存，要么是上一步已经分配好的。
        """
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []

        for req in reqs:
            first_page = _div_ceil(req.cached_len, self.page_size)
            last_page = _div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append(
                    (req.table_idx, first_page, last_page)
                )#table是地址表，记录batch内各请求各个token对应的kv缓存位置---映射
                # 具体分配会委托table来

        if needed_pages > 0:
            pages = self._allocate(needed_pages)#返回页号---分配
            tokens = self._page_to_token(pages)#具体slot，token位置
            _write_page_table(
                self.page_table, tokens, allocation_info, self.page_size
            )#写入页表

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        """分配 needed_pages 页；空闲不够就先淘汰缓存。"""
        free_pages = len(self.free_slots)
        if needed_pages > free_pages:
            evict_tokens = (needed_pages - free_pages) * self.page_size
            evicted = self.prefix_cache.evict(evict_tokens)#返回被淘汰的线性位置
            self.free_slots = torch.cat(
                [self.free_slots, evicted[:: self.page_size]]
            )#序号
            assert len(self.free_slots) >= needed_pages, (
                "Eviction did not free enough space"
            )

        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]#维护空闲页
        return allocated

    def _free(self, indices: torch.Tensor) -> None:
        """把一段 token 对应的页归还空闲池。"""
        if len(indices) > 0:
            # indices 是 token 线性位置；每页只取起始位置
            self.free_slots = torch.cat(#indices索引
                [self.free_slots, indices[:: self.page_size]]
            )#归还free

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        """页起始位置 [P] -> 每个 token 的线性位置 [P * page_size]。"""
        if self.page_size == 1:
            return pages
        offsets = torch.arange(
            self.page_size, device=self.device, dtype=torch.int32
        )
        return (pages.unsqueeze(1) + offsets).flatten()#flat---地毯？
    # [3, 1] + [4]  ->  [3, 4]，加上便宜，再拉平成一维

    # ------------------------------------------------------------------
    # 把算完的前缀插入 radix tree
    # ------------------------------------------------------------------
    def cache_req(self, req: Req, *, finished: bool) -> None:
        """把请求已经算好的前缀插入缓存，并处理页的归属。

        四段区间：

            [0, old_handle.cached_len)          原来就命中、共享的
            [old_handle.cached_len, cached_len) 本来为本请求新分配、
                                                但插入时发现已被别人缓存 -> 释放
            [cached_len, new_handle.cached_len) 本次新插入缓存
            [new_handle.cached_len, req.cached_len) 尾部不满一页，不能插入---带入下一轮decode（不能给别人用）
        """
#   0          old_handle.cached_len      cached_len      new_handle.cached_len      req.cached_len
#   |------------ 已共享--------|---- 重复页 ----|----- 新插入缓存 ------|---- 尾部未插入 ----|
#                      插入前记录的kv数   插入时发现的匹配数        插入后记录的kv数    整条req算完kv数（不满整页未插入）


        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        #   :前以,区分，为取值坐标

        old_handle = req.cache_handle
        assert old_handle is not None, "Req 必须带 cache_handle"

        cached_len, new_handle = self.prefix_cache.insert_prefix(
            insert_ids, page_indices
        )#加入并返回最新消息，（分配时已有的，分配完最新的）

        # handle 用完了，解锁旧路径
        self.unlock(old_handle)#缓存使用完了

        # 这段在插入前已经被别人缓存了，本请求的页是重复的---先存，再释放
        self._free(page_indices[old_handle.cached_len : cached_len])#请求启动时和现在的差别

        if finished:
            # 请求结束：尾部不满一页的页也还回去
            self._free(page_indices[new_handle.cached_len :])
        else:
            # 请求继续 decode：尾部页还要用，换成新 handle 并锁住
            req.cache_handle = new_handle
            self.lock(new_handle)

    # ------------------------------------------------------------------
    # 自检
    # ------------------------------------------------------------------
    def check_integrity(self) -> None:
        self.prefix_cache.check_integrity()

        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed: "
                f"free_pages({len(self.free_slots)}) + "
                f"cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.page_size > 1:
            assert torch.all(self.free_slots % self.page_size == 0)#tensor里都必须能整除


def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    """把 allocated 里的页地址按顺序写进 page_table。

    allocation_info 的每一项是 (table_idx, first_page, last_page)，
    表示这条请求的 [first_page*page_size, last_page*page_size)
    这些 token 位置要填上 allocated 里连续的页展开结果。
    """
    total = len(allocated)
    row_parts: List[torch.Tensor] = []
    col_parts: List[torch.Tensor] = []
    offset = 0

    for table_idx, first_page, last_page in allocation_info:
        length = (last_page - first_page) * page_size
        row_parts.append(
            torch.full((length,), table_idx, dtype=torch.long)
        )
        # 张量对齐，len个idx---行号
        col_parts.append(
            torch.arange(
                first_page * page_size,
                last_page * page_size,
                dtype=torch.long,
            )
        )#具体列坐标，1，2，3，4，5，6，7
        # [1,0][1,1][1,3]
        offset += length

    assert offset == total, "allocated 数量和 page_table 位置数量不一致"

    rows = torch.cat(row_parts).to(page_table.device)
    cols = torch.cat(col_parts).to(page_table.device)
    page_table[rows, cols] = allocated#写入对应page位置


__all__ = ["CacheManager"]
