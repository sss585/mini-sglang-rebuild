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

    is_prefill: bool          #处理批中每条请求
    q_starts: List[int]       # 每条请求在扁平 q 里的起始下标
    extend_lens: List[int]    # 每条请求本步的 q 长度
    cached_lens: List[int]    # 本步之前已缓存的 token 数
    device_lens: List[int]    # 本步之后的总序列长度（= kv 要 gather 的长度）
    last_indices: torch.Tensor  # [bs] 每条请求最后一个 token 在 q 里的下标

    def get_last_indices(self, bs: int) -> torch.Tensor:
        """[bs]：每条请求最后一个 token 在扁平 q 中的下标。"""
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
            #batch内
            offset += req.extend_len

        # 扁平 q 的 token 总数必须等于所有请求 extend_len 之和---给的input就是需要算的
        assert offset == batch.input_ids.numel(), (offset, batch.input_ids.numel())
        #每一层都在被缓存，每一层都拼接加入了 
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

    def forward(#每一层计算的最后一步
            # 将上一函数计算出的kv缓存下来，然后计算attention，作为下一层输入
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        ctx = get_global_ctx()#推理的环境消息
        meta = batch.attn_metadata
        assert isinstance(meta, TorchRefMetadata)

        # 1. 先把“本步新算出的” K/V 写进池子。
        #
        # 注意：这里保存的不是上一轮，而是本次 forward 的 k/v 参数
        # （AttentionLayer 刚刚为当前 token 算出来的 K/V）。
        # 历史轮次的 K/V 已经在之前的 forward 调用里存好了。
        #
        # 为什么必须先写再 gather：
        # 因果 attention 里 token 要能 attend 到自己。
        # 如果先 gather 再写，当前 token 的 K/V 还不在池子里，
        # 它就会从 attention 里“消失”（decode 时甚至完全看不到新 token）。
        ctx.kv_cache.store_kv(k, v, batch.out_loc, layer_id)
        # 推理的最后一步，kv已经算出来了---为了解耦合在这里存，kv计算独立出去
        # 2. 每层取一次扁平视图：[num_pages * page_size, heads, dim]
        num_kv_heads = k.shape[1]
        head_dim = k.shape[2]
        k_flat = ctx.kv_cache.k_cache(layer_id).view(-1, num_kv_heads, head_dim)
        v_flat = ctx.kv_cache.v_cache(layer_id).view(-1, num_kv_heads, head_dim)
        # -1 ---前面的合并成一维，即绝对坐标

        num_qo_heads = q.shape[1]
        assert num_qo_heads % num_kv_heads == 0
        repeat = num_qo_heads // num_kv_heads #不够，补

        outputs: List[torch.Tensor] = []
        for i, req in enumerate(batch.reqs):
            q_len = meta.extend_lens[i]
            q_start = meta.q_starts[i]
            kv_len = meta.device_lens[i]

            q_i = q[q_start : q_start + q_len]  # [q_len, Hq, D]
                # 切出来

            # 3. 用 page table 取这条请求的全部 K/V---从对应的kv地址处取kv_len个缓存的坐标
            indices = ctx.page_table[req.table_idx, :kv_len].to(
                device=q.device, dtype=torch.long
            )
            k_all = k_flat[indices]  # [kv_len, Hkv, D]---取出
            v_all = v_flat[indices] #一个gather批量完成

            # 4. GQA：把每个 KV head 复制 repeat 次
            if repeat > 1:
                k_all = k_all.repeat_interleave(repeat, dim=1)
                v_all = v_all.repeat_interleave(repeat, dim=1)

            # SDPA 需要 [B, heads, L, D]
            q_b = q_i.transpose(0, 1).unsqueeze(0)      # [1, Hq, q_len, D]
            k_b = k_all.transpose(0, 1).unsqueeze(0)    # [1, Hq, kv_len, D]
            v_b = v_all.transpose(0, 1).unsqueeze(0)       #处理格式---交换0，1维，插入第0维，大小为1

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
                # 情况 3：chunked prefill（前缀已缓存，本步只算一个 chunk）。
                #
                # 此时 q_len < kv_len，query 只是整条序列末尾的一段。
                # 不能直接用 is_causal=True：它假设 q/k 是方阵、并且
                # 从位置 0 开始对齐；而这里 query 的全局位置是
                # cached_len .. cached_len+q_len-1。
                #
                # query 的全局位置：
                #   第 0 个 query -> cached_len
                #   第 1 个 query -> cached_len + 1
                # key 的全局位置：0 .. kv_len-1
                #
                # mask[i, j] = True 表示第 i 个 query 可以看第 j 个 key，
                # 条件是 key 位置 <= query 位置。
                #
                # 例子：cached_len=4, q_len=2, kv_len=6
                #   q_pos = [4, 5]
                #   k_pos = [0, 1, 2, 3, 4, 5]
                #   mask = [[T, T, T, T, T, F],
                #           [T, T, T, T, T, T]]
                q_pos = torch.arange(q_len, device=q.device) + cached_len #当前q
                k_pos = torch.arange(kv_len, device=q.device)
                mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [q_len, kv_len]
                #不同位置插入一维----改成正交，能看到k的位置<=q的逐项去取

                # SDPA 的 bool mask：True = 参与 attention。
                # unsqueeze(0).unsqueeze(0) 变成 [1, 1, q_len, kv_len]，
                # 在 batch 维和 heads 维广播。---无掩码限制---都要做
                out = F.scaled_dot_product_attention(
                    q_b,
                    k_b,
                    v_b,
                    attn_mask=mask.unsqueeze(0).unsqueeze(0),
                    scale=head_dim**-0.5,
                )

            # out: [1, Hq, q_len, D]
            # squeeze(0)      -> [Hq, q_len, D]---squeeze---挤压，缩维
            # transpose(0, 1) -> [q_len, Hq, D]
            # 恢复成 AttentionLayer 期望的“序列在前”布局。
            outputs.append(out.squeeze(0).transpose(0, 1))

        # 每条请求的输出按请求顺序拼回 [T, Hq, D]，----一维度=绝对位置
        # 与输入的 q 行顺序一一对应。
        return torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # M6 才需要；M2 先留空。
    # ------------------------------------------------------------------
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        del max_seq_len, bs_list  # M6 实现，先占位

    def prepare_for_capture(self, batch: Batch) -> None:
        del batch  # M6 实现，先占位

    def prepare_for_replay(self, batch: Batch) -> None:
        del batch  # M6 实现，先占位
