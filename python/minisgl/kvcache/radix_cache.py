"""Radix cache：跨请求复用相同前缀的 KV（M5）。

核心思想
========

把 token 序列组织成一棵前缀树（radix tree）：

    root
     ├── "The capital of" ── " France"     -> 节点 A
     │                    └─ " Japan"      -> 节点 B
     └── "Hello"                            -> 节点 C

- 每条边是一段 token（通常按 page_size 对齐）；
- 节点保存这段 token 在 KV 池里的**线性位置**；
- 两个请求共享前缀时，它们的节点指向同一批 KV 页；
- 叶子节点可以按 LRU 淘汰；被 lock 的节点不能淘汰。

为什么节点存一段而不是一个 token
--------------------------------

如果每个 token 一个节点，树会非常深、节点数等于 token 数。
把"一段连续 token"压成一个节点，查找和插入都按段处理，节点数更少。

前缀匹配的粒度
--------------

只缓存 **整页**：

    page_size = 4
    已缓存 8 个 token（2 页）
    新请求的前 6 个 token 与缓存相同
    -> 只能命中 4 个 token（向下对齐到页）

因为 KV 池按页分配，半页无法安全共享/淘汰。

lock / 引用计数
---------------

`match_prefix` 返回的 handle 指向树中某个节点。如果这个节点在使用期间
被别的请求淘汰，K/V 就没了。所以使用前必须 `lock_handle`：

- 锁从节点一路加到 root；
- 路径上每个节点 ref_count += 1；
- ref_count > 0 的节点不参与淘汰；
- 用完后 `unlock`，引用计数减回去。

淘汰
----

只淘汰**叶子**且 ref_count == 0 的节点，按 timestamp（LRU）从小到大。
删掉一个叶子后，它的父节点可能也变成叶子，再放进候选堆。

M5 的实现是纯 PyTorch / Python 的参考版，正确优先；
M6 之后可以换成更紧凑的 kernel 实现。
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple, TypeAlias

import torch

from .base import (
    BaseCacheHandle,
    BasePrefixCache,
    InsertResult,
    MatchResult,
    SizeInfo,
)

KEY_FN: TypeAlias = Callable[[torch.Tensor], Any]
# Callable[[A, B],  R]----一个函数
#          ↑ 参数   ↑ 返回值

def _align_down(num: int, alignment: int) -> int:
    return (num // alignment) * alignment


class RadixTreeNode:
    """前缀树的一个节点。

    - `_key`：这段 token（CPU，int64）
    - `_value`：这段 token 在 KV 池里的线性位置（GPU 或 CPU，int32）
    - `length`：段长，等于 len(_key)
    - `children`：按“下一段 token 的 key”索引
    - `ref_count`：有多少个 handle 锁住了这条路径
    - `timestamp`：最近访问时间，用于 LRU
    """

    counter: int = 0

    def __init__(self, key_fn: KEY_FN, tic: int | None = None) -> None:
        self.key_fn = key_fn
        self.children: Dict[Any, RadixTreeNode] = {}#key---any
        self._parent: RadixTreeNode | None = None
        self.ref_count: int = 0

        # 给每个节点一个唯一 id，便于调试
        self.uuid = RadixTreeNode.counter
        RadixTreeNode.counter += 1
        self.timestamp = tic or time.monotonic_ns()

        # set_key_value 之后才有意义；root 没有 key/value
        self._key: torch.Tensor
        self._value: torch.Tensor #token与其对应的kv缓存节点的对应
        self._length: int = 0

    def set_key_value(self, key: torch.Tensor, value: torch.Tensor) -> None:
        assert len(key) == len(value)
        self._key = key
        self._value = value
        self._length = len(key)

    def set_parent(self, parent: RadixTreeNode) -> None:
        self._parent = parent
        # 父节点用“这段 token 的 key”作为边的索引
        parent.children[self.key_fn(self._key)] = self
        # key_fn 解码，返回可hash对象

    @property
    def length(self) -> int:
        return self._length

    @property
    def parent(self) -> RadixTreeNode:
        assert self._parent is not None
        return self._parent

    @property
    def value(self) -> torch.Tensor:
        return self._value

    def is_root(self) -> bool:
        return self._parent is None

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def get_match_len(self, input_ids: torch.Tensor) -> int:
        """返回这个节点能匹配 input_ids 开头多少个 token。"""
        n = min(self.length, len(input_ids))
        if n == 0:
            return 0
        equal = self._key[:n] == input_ids[:n]
        if bool(equal.all()):
            return n
        # 第一个不相等的下标
        return int((~equal).nonzero(as_tuple=False)[0].item())
    # nonzero，返回非true元素下标，取[0]tensor后，转成python对象---int

    def split_at(self, pos: int) -> RadixTreeNode:
        """把当前节点从 pos 处切开，返回前半段的新节点。

        原来：parent -> self(key[0:len])
        之后：parent -> new(key[0:pos]) -> self(key[pos:len])
        """
        assert 0 < pos < self.length
        parent = self.parent

        new_node = RadixTreeNode(self.key_fn, self.timestamp)
        new_node.set_key_value(self._key[:pos], self._value[:pos])
        new_node.set_parent(parent)
        # 锁计数属于整条路径，切出来的两段都继承
        new_node.ref_count = self.ref_count

        self.set_key_value(self._key[pos:], self._value[pos:])
        self.set_parent(new_node)

        return new_node

    def __lt__(self, other: RadixTreeNode) -> bool:
        # heapq 按 timestamp 排序：越老越先被淘汰---lt排序，小时间在前
        return self.timestamp < other.timestamp


@dataclass(frozen=True)
class RadixCacheHandle(BaseCacheHandle):
    """前缀匹配 / 插入返回的句柄。"""

    node: RadixTreeNode

    def get_matched_indices(self) -> torch.Tensor:
        """沿 node 到 root 收集 value，拼成 [cached_len] 的线性位置。"""
        node = self.node
        value_list: List[torch.Tensor] = []
        while not node.is_root():
            value_list.append(node.value)
            node = node.parent
        if not value_list:
            return torch.empty(0, dtype=torch.int32)
        value_list.reverse()#node->root---去反转
        return torch.cat(value_list)#---变成大list
    # cat，将多个张量按某个维度凭借成一个长张量

class RadixPrefixCache(BasePrefixCache):
    def __init__(self, device: torch.device, page_size: int) -> None:
        super().__init__()
        self.device = device
        self.page_size = page_size
        self.key_fn = _get_key_fn(page_size) #取key工具
        self.empty_tensor = torch.empty(0, dtype=torch.int32, device=device)

        self.evictable_size = 0
        self.protected_size = 0
        # 可动和不可动的？

        self.root_node = RadixTreeNode(self.key_fn)
        # root 永远被锁住，防止整棵树被淘汰
        self.root_node.ref_count = 1

    # ------------------------------------------------------------------
    # lock / unlock
    # ------------------------------------------------------------------
    def lock_handle(self, handle: BaseCacheHandle, unlock: bool = False) -> None:
        assert isinstance(handle, RadixCacheHandle)
        node = handle.node

        if unlock:
            while not node.is_root():
                node.ref_count -= 1
                assert node.ref_count >= 0
                if node.ref_count == 0:
                    self.evictable_size += node.length
                    self.protected_size -= node.length
                node = node.parent
        else:
            while not node.is_root():
                if node.ref_count == 0:
                    self.evictable_size -= node.length
                    self.protected_size += node.length
                node.ref_count += 1
                node = node.parent
                # 是整条路径向上递归改变

    # ------------------------------------------------------------------
    # 匹配 / 插入
    # ------------------------------------------------------------------
    def match_prefix(self, input_ids: torch.Tensor) -> MatchResult:
        """查找 input_ids 的最长已缓存前缀。"""
        node, prefix_len = self._tree_walk(input_ids)
        return MatchResult(RadixCacheHandle(prefix_len, node))

    def insert_prefix(
        self,
        input_ids: torch.Tensor,
        indices: torch.Tensor,
    ) -> InsertResult:
        """把 input_ids[:insert_len] 插入缓存。

        - 已经命中的部分不重复插入；
        - 只插入整页部分，尾部不满一页的留到下一次或直接释放。
        """
        insert_len = _align_down(len(input_ids), self.page_size)
        input_ids = input_ids[:insert_len]#除法，尾部丢弃一点
        indices = indices[:insert_len]

        node, prefix_len = self._tree_walk(input_ids)#---找到最后的节点
        if prefix_len != insert_len:
            # 从 prefix_len（有整夜缓存的部分） 到 insert_len 是新的一段
            new_node = RadixTreeNode(self.key_fn)
            new_node.set_key_value(
                input_ids[prefix_len:],
                indices[prefix_len:].clone(),#可能直接取的视图，防止被修改
            )
            new_node.set_parent(node)
            self.evictable_size += new_node.length
            node = new_node

        return InsertResult(prefix_len, RadixCacheHandle(insert_len, node))#对象，传递信息

    # ------------------------------------------------------------------
    # 淘汰
    # ------------------------------------------------------------------
    def evict(self, size: int) -> torch.Tensor:
        """淘汰至少 size 个 token，返回对应的线性位置。"""
        if size == 0:
            return self.empty_tensor
        assert size <= self.evictable_size, (
            f"Cannot evict {size}, only {self.evictable_size} is evictable"#evict驱逐
        )

        leaves = self._collect_leaf_nodes_for_evict()
        heapq.heapify(leaves)#小根堆---最老节点
        evicted_indices: List[torch.Tensor] = []
        evicted_size = 0

        while evicted_size < size:
            assert leaves, (
                f"Cannot evict enough cache, need {size}, "
                f"only {evicted_size} evicted"
            )
            node = heapq.heappop(leaves)
            assert node.ref_count == 0 and node.is_leaf() and not node.is_root()

            evicted_size += node.length
            evicted_indices.append(node.value)
            self.evictable_size -= node.length

            parent = node.parent
            del parent.children[self.key_fn(node._key)]

            # 父节点可能变成新的叶子
            if parent.is_leaf() and parent.ref_count == 0:
                heapq.heappush(leaves, parent)

        return torch.cat(evicted_indices)

    def reset(self) -> None:
        self.root_node = RadixTreeNode(self.key_fn)
        self.root_node.ref_count = 1
        self.evictable_size = 0
        self.protected_size = 0

    @property
    def size_info(self) -> SizeInfo:
        return SizeInfo(
            evictable_size=self.evictable_size,
            protected_size=self.protected_size,
        )

    def check_integrity(self) -> None:
        """自检：统计树上节点长度，和 size_info 对账。"""
        evictable = 0
        protected = 0
        stack: List[RadixTreeNode] = [self.root_node]

        while stack:
            node = stack.pop()
            for child in node.children.values():
                assert child.parent is node
                if child.ref_count > 0:
                    protected += child.length
                else:
                    evictable += child.length
                stack.append(child)

        if (evictable, protected) != (self.evictable_size, self.protected_size):
            raise RuntimeError(
                "Radix cache integrity check failed: "
                f"tree=({evictable}, {protected}), "
                f"size_info=({self.evictable_size}, {self.protected_size})"
            )

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _tree_walk(
        self,
        input_ids: torch.Tensor,
    ) -> Tuple[RadixTreeNode, int]:
        """沿树走，返回 (最后匹配的节点, 匹配长度)。

        如果只匹配到某个节点的一部分，会在匹配处 split。
        """
        prefix_len = 0
        indice_len = len(input_ids)
        node = self.root_node
        tic = time.monotonic_ns()

        while prefix_len < indice_len:
            child = node.children.get(self.key_fn(input_ids[prefix_len:]))
            if child is None:
                return node, prefix_len

            node = child
            # 比较这一段 token
            match_len = node.get_match_len(input_ids[prefix_len:])
            match_len = _align_down(match_len, self.page_size)
            
            prefix_len += match_len

            if match_len != node.length:
                # 只匹配了节点的一部分：切开，后半段留给其他分支
                node = node.split_at(match_len)
                node.timestamp = tic
                return node, prefix_len

            # 完整匹配：更新 LRU 时间
            node.timestamp = tic

        return node, prefix_len  #返回整页缓存，半页的重新运算

    def _collect_leaf_nodes_for_evict(self) -> List[RadixTreeNode]:
        """收集所有 ref_count == 0 的叶子。"""
        stack: List[RadixTreeNode] = [self.root_node]
        leaves: List[RadixTreeNode] = []

        while stack:
            node = stack.pop()
            if node.is_leaf():
                if not node.is_root() and node.ref_count == 0:
                    leaves.append(node)
            else:
                stack.extend(node.children.values())

        return leaves


def _get_key_fn(page_size: int) -> KEY_FN:
    """节点的边 key：用这一段的前 page_size 个 token 做索引。---返回一页子序列，作为key"""
    if page_size == 1:
        return lambda x: x[0].item()
    return lambda x: tuple(x[:page_size].tolist())

# 工厂函数，返回一个取序列中一个页大小的片段出来作为key，去取相应节点

__all__ = ["RadixPrefixCache", "RadixCacheHandle", "RadixTreeNode"]
