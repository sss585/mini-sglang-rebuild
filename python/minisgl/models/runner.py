"""M2 的临时 runner：串起 Context / Batch / Req，跑 prefill 和 decode。

它模拟了原仓库 Scheduler 的一小部分职责：

1. 创建 Context、KV cache、attention backend、page table；
2. 为 prefill / decode 构造 Batch；
3. 在 Context.forward_batch() 里调用 model.forward()。

M6 会用真正的 Engine 取代它。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from minisgl.attention import TorchRefBackend
from minisgl.core import Batch, Context, Req, reset_global_ctx, set_global_ctx
from minisgl.kvcache import MHAKVCache

if TYPE_CHECKING:
    from minisgl.models.config import ModelConfig
    from minisgl.models.qwen3 import Qwen3ForCausalLM


class SimpleRunner:
    """单请求 runner，只支持一条序列。"""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        config: ModelConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        page_size: int = 1,
        max_seq_len: int = 64,
    ) -> None:
        # 一个进程通常只有一个全局 Context；测试里创建多个 runner 前先清空。
        reset_global_ctx()

        self.model = model
        self.device = device
        self.max_seq_len = max_seq_len

        num_pages = math.ceil(max_seq_len / page_size)

        ctx = Context(page_size=page_size)
        ctx.kv_cache = MHAKVCache(
            num_kv_heads=config.num_kv_heads,
            num_layers=config.num_layers,
            head_dim=config.head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
        )
        ctx.attn_backend = TorchRefBackend()

        # page_table 行 0 给唯一请求用；行 1 留作 dummy（M6 CUDA graph 用）。
        ctx.page_table = torch.zeros(
            (2, max_seq_len), dtype=torch.int32, device=device
        )
        # M2 使用连续分配：第 i 个 token 的线性位置就是 i。
        ctx.page_table[0] = torch.arange(
            max_seq_len, dtype=torch.int32, device=device
        )

        set_global_ctx(ctx)

        self.ctx = ctx
        self.req: Req | None = None

    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """输入整段 prompt，返回 [bs, vocab] 的 logits（单请求时 bs=1）。

        模型只对每条请求的最后一个 token 做 lm_head；前面的 hidden
        仍然会计算，用于产生 K/V 和因果 attention。
        """
        input_ids = input_ids.detach().cpu().view(-1)
        T = input_ids.numel()
        assert 0 < T <= self.max_seq_len

        self.req = Req(
            input_ids=input_ids,
            table_idx=0,
            cached_len=0,
            output_len=self.max_seq_len - T,
            uid=0,
        )

        batch = Batch(reqs=[self.req], phase="prefill")
        batch.input_ids = input_ids.to(self.device)
        batch.positions = torch.arange(T, device=self.device)
        batch.out_loc = self.ctx.page_table[0, :T].long()
        self.ctx.attn_backend.prepare_metadata(batch)

        with self.ctx.forward_batch(batch):
            return self.model()

    def decode(self, token: int) -> torch.Tensor:
        """把上一个新 token 追加进序列，只算这 1 个 token，返回 [1, vocab]。"""
        assert self.req is not None

        # 先追加 token，再推进长度：
        #   cached_len = 旧 device_len，device_len += 1
        self.req.append_host(torch.tensor([token], dtype=torch.long))
        self.req.complete_one()

        pos = self.req.device_len - 1
        assert pos < self.max_seq_len

        batch = Batch(reqs=[self.req], phase="decode")
        batch.input_ids = torch.tensor(
            [token], dtype=torch.long, device=self.device
        )
        batch.positions = torch.tensor([pos], dtype=torch.long, device=self.device)
        batch.out_loc = self.ctx.page_table[0, pos : pos + 1].long()
        self.ctx.attn_backend.prepare_metadata(batch)

        with self.ctx.forward_batch(batch):
            return self.model()


__all__ = ["SimpleRunner"]
