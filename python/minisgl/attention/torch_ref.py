"""PyTorch 版 paged attention（M2 参考实现）。

计算步骤
========

1. 把本步新算出的 K/V 写进 cache：
       store_kv(k, v, batch.out_loc, layer_id)

2. 对每条请求，用 page table 取出它的全部 K/V：
       indices = page_table[req.table_idx, :req.device_len]
       k_all = k_cache.view(-1, heads, dim)[indices]

3. 做 attention：
   - prefill：q_len = extend_len，因果 mask（只能看自己和前面的 token）
   - decode ：q_len = 1，所有历史 token 都能看

4. GQA：KV heads 少于 Q heads 时，把每个 KV head 复制若干次。

这是"正确但慢"的实现：按请求循环，每层都重新 gather。
M6 会换成 FlashInfer 的 kernel。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F

from minisgl.attention.base import BaseAttnBackend, BaseAttnMetadata
from minisgl.core import get_global_ctx

if TYPE_CHECKING:
    from minisgl.core import Batch


@dataclass
class TorchRefMetadata(BaseAttnMetadata):
    """把 Batch 里的信息整理成 attention 好用的形式。"""

    is_prefill: bool
    q_starts: List[int]       # 每条请求在扁平 q 里的起始下标
    extend_lens: List[int]    # 每条请求本步的 q 长度
    cached_lens: List[int]    # 本步之前已缓存的 token 数
    device_lens: List[int]    # 本步之后的总序列长度（= kv 要 gather 的长度）
    last_indices: torch.Tensor  # [bs] 每条请求最后一个 token 在 q 里的下标

    def get_last_indices(self, bs: int) -> torch.Tensor:
        assert bs == len(self.q_starts)
        return self.last_indices


class TorchRefBackend(BaseAttnBackend):
    def prepare_metadata(self, batch: Batch) -> None:
        q_starts: List[int] = []
        extend_lens: List[int] = []
        cached_lens: List[int] = []
        device_lens: List[int] = []
        last_indices: List[int] = []

        offset = 0
        for req in batch.reqs:
            q_starts.append(offset)
            extend_lens.append(req.extend_len)
            cached_lens.append(req.cached_len)
            device_lens.append(req.device_len)
            last_indices.append(offset + req.extend_len - 1)
            offset += req.extend_len

        # 扁平 q 的 token 总数必须等于所有请求 extend_len 之和
        assert offset == batch.input_ids.numel(), (offset, batch.input_ids.numel())

        batch.attn_metadata = TorchRefMetadata(
            is_prefill=batch.is_prefill,
            q_starts=q_starts,
            extend_lens=extend_lens,
            cached_lens=cached_lens,
            device_lens=device_lens,
            last_indices=torch.tensor(
                last_indices,
                dtype=torch.long,
                device=batch.input_ids.device,
            ),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        ctx = get_global_ctx()
        meta = batch.attn_metadata
        assert isinstance(meta, TorchRefMetadata)

        # 1. 本步 K/V 写进池子
        ctx.kv_cache.store_kv(k, v, batch.out_loc, layer_id)

        # 2. 每层取一次扁平视图：[num_pages * page_size, heads, dim]
        num_kv_heads = k.shape[1]
        head_dim = k.shape[2]
        k_flat = ctx.kv_cache.k_cache(layer_id).view(-1, num_kv_heads, head_dim)
        v_flat = ctx.kv_cache.v_cache(layer_id).view(-1, num_kv_heads, head_dim)

        num_qo_heads = q.shape[1]
        assert num_qo_heads % num_kv_heads == 0
        repeat = num_qo_heads // num_kv_heads

        outputs: List[torch.Tensor] = []
        for i, req in enumerate(batch.reqs):
            q_len = meta.extend_lens[i]
            q_start = meta.q_starts[i]
            kv_len = meta.device_lens[i]

            q_i = q[q_start : q_start + q_len]  # [q_len, Hq, D]

            # 3. 用 page table 取这条请求的全部 K/V
            indices = ctx.page_table[req.table_idx, :kv_len].to(
                device=q.device, dtype=torch.long
            )
            k_all = k_flat[indices]  # [kv_len, Hkv, D]
            v_all = v_flat[indices]

            # 4. GQA：把每个 KV head 复制 repeat 次
            if repeat > 1:
                k_all = k_all.repeat_interleave(repeat, dim=1)
                v_all = v_all.repeat_interleave(repeat, dim=1)

            # SDPA 需要 [B, heads, L, D]
            q_b = q_i.transpose(0, 1).unsqueeze(0)      # [1, Hq, q_len, D]
            k_b = k_all.transpose(0, 1).unsqueeze(0)    # [1, Hq, kv_len, D]
            v_b = v_all.transpose(0, 1).unsqueeze(0)

            cached_len = meta.cached_lens[i]

            # 三种情况：
            # 1. 完整 prefill（cached_len=0 且 q_len=kv_len）：
            #    用 is_causal=True，和 M1/HF 的 SDPA 路径保持一致；
            # 2. decode（q_len=1）：没有未来 token 需要遮，直接不做 mask；
            # 3. chunked prefill（cached_len > 0 且 q_len < kv_len）：
            #    显式构造因果 mask，query 的全局位置是 cached_len + i。
            if cached_len == 0 and q_len == kv_len:
                out = F.scaled_dot_product_attention(
                    q_b,
                    k_b,
                    v_b,
                    is_causal=True,
                    scale=head_dim**-0.5,
                )
            elif q_len == 1:
                out = F.scaled_dot_product_attention(
                    q_b,
                    k_b,
                    v_b,
                    is_causal=False,
                    scale=head_dim**-0.5,
                )
            else:
                q_pos = torch.arange(q_len, device=q.device) + cached_len
                k_pos = torch.arange(kv_len, device=q.device)
                mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [q_len, kv_len]
                out = F.scaled_dot_product_attention(
                    q_b,
                    k_b,
                    v_b,
                    attn_mask=mask.unsqueeze(0).unsqueeze(0),
                    scale=head_dim**-0.5,
                )
            outputs.append(out.squeeze(0).transpose(0, 1))  # [q_len, Hq, D]

        return torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # M6 才需要；M2 先留空。
    # ------------------------------------------------------------------
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        pass

    def prepare_for_capture(self, batch: Batch) -> None:
        pass

    def prepare_for_replay(self, batch: Batch) -> None:
        pass
