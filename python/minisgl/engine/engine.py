"""最小 Engine（M3）：持有模型、KV cache、page table 和 sampler。

职责边界
========

- Scheduler 负责"这一步要算哪些请求"（构造 Batch、填 input_ids/positions/out_loc）；
- Engine 负责"把 Batch 真的算出来"（forward + complete_one + 采样）。

M3 的 Engine 刻意很小：

- 不做 CUDA graph（M6）；
- 不做多进程/通信（M7/M9）；
- 不负责调度策略，只提供 `forward_batch`。

资源布局
========

M3 还没有真正的页分配器，用"静态连续区域"代替：

    每个 table_idx 对应 KV 池里一段固定长度 stride 的区域
    page_table[row, i] = row * stride + i

    stride = align_up(max_seq_len, page_size)

这样不同请求的 token 不会写到同一个线性位置。
M5 会把这里换成按需分配 + Radix cache。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import torch

from minisgl.attention import TorchRefBackend
from minisgl.core import Batch, Context, reset_global_ctx, set_global_ctx
from minisgl.kvcache import MHAKVCache

from .sample import BatchSamplingArgs, Sampler

if TYPE_CHECKING:
    from minisgl.models.config import ModelConfig
    from minisgl.models.qwen3 import Qwen3ForCausalLM


class ForwardOutput(NamedTuple):
    """一次 forward + sampling 的输出。

    - next_tokens_gpu：留在 GPU 上，下一步可以直接用；
    - next_tokens_cpu：拷回 CPU，调度器用它更新请求状态。

    原仓库还有一个 copy_done_event（overlap scheduling 用），
    M8 做重叠调度时再加。
    """

    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor


class Engine:
    """单卡、单进程的最小推理引擎。"""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        config: ModelConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        page_size: int = 1,
        max_running_req: int = 4,
        max_seq_len: int = 64,
    ) -> None:
        # 一个进程只有一个全局 Context；测试里创建多个 Engine 前先清空。
        reset_global_ctx()

        assert page_size >= 1
        assert max_running_req >= 1
        assert max_seq_len >= 1

        self.model = model
        self.device = device
        self.dtype = dtype
        self.page_size = page_size
        self.max_running_req = max_running_req
        self.max_seq_len = max_seq_len

        # 每个请求在 KV 池里占一段长度为 stride 的连续区域。
        # stride 按页大小向上取整，保证不同请求不会共享一页
        #（M3 用不到页的所有权，但这样和 M5 的分配粒度一致）。
        self.stride = math.ceil(max_seq_len / page_size) * page_size
                    #向上取整

        # 多留 1 页给 dummy（M6 的 CUDA graph 需要一个永远有效的地址）。
        self.num_pages = max_running_req * (self.stride // page_size) + 1

        ctx = Context(page_size=page_size)
        ctx.kv_cache = MHAKVCache(
            num_kv_heads=config.num_kv_heads,
            num_layers=config.num_layers,
            head_dim=config.head_dim,
            num_pages=self.num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
        )
        ctx.attn_backend = TorchRefBackend()

        # 行 0..max_running_req-1 给真实请求；最后一行给 dummy。
        page_table = torch.zeros(
            (max_running_req + 1, max_seq_len),
            dtype=torch.int32,
            device=device,
        )
        for row in range(max_running_req):
            start = row * self.stride
            page_table[row] = torch.arange(#生成等差数列---标记位置
                start,
                start + max_seq_len,
                dtype=torch.int32,
                device=device,
            )

        # dummy 行全部指向池子最后一个位置；M3 不会用到它。---补位的统一交给它们一个有用地址·无所谓变化
        page_table[max_running_req].fill_(self.num_pages * page_size - 1)
        ctx.page_table = page_table

        set_global_ctx(ctx)

        self.ctx = ctx
        self.page_table = page_table
        self.sampler = Sampler(device=device, vocab_size=config.vocab_size)
        #请求上下文状态/分页显存/采样器

    def forward_batch(
        self,
        batch: Batch,
        args: BatchSamplingArgs,
    ) -> ForwardOutput:
        """计算一个 batch，采样出每条请求的下一个 token。

        调用前提（由 Scheduler.prepare_batch 保证）：

        - batch.input_ids / positions / out_loc 已经填好；
        - batch.attn_metadata 已经由 attention backend 准备好。
        """
        # forward 期间把 batch 挂到全局 Context 上，
        # AttentionLayer 在模型深处通过 get_global_ctx().batch 取它。
        with self.ctx.forward_batch(batch):
            logits = self.model()  # [bs, vocab]//前向---model是前向
            # 把batch信息挂载到ctx上之后，交给.model内部去调用

        # 推进每条请求的长度：
        #   cached_len = 旧 device_len
        #   device_len += 1
        # 这里只是"预留"下一个 token 的位置，token 本身由 Scheduler
        # 拿到采样结果后 append_host 追加。
        for req in batch.reqs:
            req.complete_one()  #完成，前进一步

        next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(
            torch.int32
        )#改变token序号格式---返回token选择的下标
        next_tokens_cpu = next_tokens_gpu.cpu()
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu)


__all__ = ["Engine", "ForwardOutput"]
