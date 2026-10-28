"""MHA（Multi-Head Attention）的 KV cache 存储池。

底层只分配一块连续大张量：

    [2, num_layers, num_pages, page_size, num_kv_heads, head_dim]
     ↑
     K / V

每层的视图：

    k_cache(layer) -> [num_pages, page_size, num_kv_heads, head_dim]

把前两维展平，就是 attention 使用的"线性位置"：

    [num_pages * page_size, num_kv_heads, head_dim]
     ↑
     out_loc 里的整数就是往这个维度索引

例如 page_size=4：
    线性位置 0..3   -> page 0 的 4 个 slot
    线性位置 4..7   -> page 1 的 4 个 slot
    线性位置 7      -> page 1, slot 3
    slot---槽位，第几个位置----先定义token位置，再取对应的矩阵（头*维度）

为什么用一块大张量而不是 K/V 分开：
- 分配一次即可，减少碎片；
- K/V 的形状和生命周期完全一致；
- 用 `_kv_buffer[0]` / `_kv_buffer[1]` 取视图，不会再拷贝。
"""

from __future__ import annotations

import torch

from minisgl.kvcache.base import BaseKVCachePool


class MHAKVCache(BaseKVCachePool):
    """按层存放 K/V 的分页池。

    M1/M2 是 tp=1，所以 num_kv_heads 不切分。
    M9 做 Tensor Parallel 时，会按 rank 切分 KV heads（原仓库用 local_kv_heads）。
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.num_pages = num_pages
        self.page_size = page_size

        # 一整块 K/V 缓冲。torch.empty 不做初始化，内容无意义；
        # 真正被读取的位置一定先经过 store_kv 写入。
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )

        self._num_layers = num_layers
        # [num_layers, num_pages, page_size, heads, dim] 的两个视图
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]

        self._device = device
        # store_kv 用这个形状做索引：[总 token 槽位, heads, dim]
        self._storage_shape = (num_pages * page_size, num_kv_heads, head_dim)

    def k_cache(self, index: int) -> torch.Tensor:
        """第 index 层的 K 池，形状 [num_pages, page_size, heads, dim]。"""
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        """第 index 层的 V 池，形状 [num_pages, page_size, heads, dim]。"""
        return self._v_buffer[index]

    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        out_loc: torch.Tensor, #小
        layer_id: int,#大
    ) -> None:
        """把本步的 K/V 写到第 layer_id 层。

        参数：
        - k, v:    [num_tokens, num_kv_heads, head_dim]
        - out_loc: [num_tokens]，每个元素是线性位置---内部存的是位置，表示每个token对应储存
                   （page_id * page_size + 页内偏移）---长一维
        - layer_id: 第几层---优先按 层/位置分步
        """
        assert k.shape == (out_loc.numel(), self.num_kv_heads, self.head_dim)
        assert v.shape == k.shape
        assert k.dtype == self.dtype and v.dtype == self.dtype

        # [num_pages, page_size, heads, dim] -> [num_pages * page_size, heads, dim]
        k_view = self._k_buffer[layer_id].view(self._storage_shape)
        v_view = self._v_buffer[layer_id].view(self._storage_shape)
        # 二维变换为一个长一维，方便out_loc中直接对应

        # out_loc 可能是 int32、也可能在 CPU 上；索引需要 long 且与池同设备。
        idx = out_loc.to(device=self._device, dtype=torch.long)

        # 高级索引赋值：k_view[idx] 的形状是 [T, heads, dim]
        # 与 k 完全一致，所以直接写入。
        k_view[idx] = k
        v_view[idx] = v
        # 逐个对应idx和k取存入

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
