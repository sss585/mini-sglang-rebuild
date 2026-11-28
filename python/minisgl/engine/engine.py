"""Engine：持有模型、KV cache、page table、sampler 和 graph runner。

职责边界
========

- Scheduler 负责"这一步要算哪些请求"（构造 Batch、填 input_ids/positions/out_loc）；
- Engine 负责"把 Batch 真的算出来"（forward + complete_one + 采样）。

M6 的 Engine 可以：

- 由 `Engine.from_config()` 自己读 HF config、meta 建模型、加载权重；
- 按剩余显存计算 KV 页数；
- 配置 page table / dummy page；
- 可选地使用 GraphRunner（当前 torch_ref 后端不支持捕获，会自动关闭）。

资源布局
========

page_table 的行/列在启动时固定，但内容由 CacheManager 按需填写：

    page_table[row, i] = 第 i 个 token 的 K/V 线性位置

KV 池额外多分配 1 页给 dummy 请求。
# 用于填充batch，token全部指向多分配的一页
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import TYPE_CHECKING, NamedTuple

import torch

from minisgl.attention import TorchRefBackend
from minisgl.core import (
    Batch,
    Context,
    Req,
    SamplingParams,
    reset_global_ctx,
    set_global_ctx,
)
from minisgl.kvcache import MHAKVCache
from minisgl.distributed import (
    DistributedInfo, all_reduce, broadcast, get_distributed_info,
    validate_process_group,
)

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory
from .sample import BatchSamplingArgs, Sampler

if TYPE_CHECKING:
    from minisgl.models.config import ModelConfig
    from minisgl.models.qwen3 import Qwen3ForCausalLM


class ForwardOutput(NamedTuple):
    """一次 forward + sampling 的输出。

    - next_tokens_gpu：留在 GPU 上，下一步可以直接用；
    - next_tokens_cpu：pinned CPU 结果，异步调用者须先等 event 再读取；
    - copy_done_event：GPU token_pool 写入和 D2H 完成事件，CPU 路径为 None。
                                        设备到主机
    forward_batch() 会等待事件，forward_batch_async() 把等待留给调度器。
    """

    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    # overlap scheduling 用：D2H 拷贝完成、token_pool 写入完成
    copy_done_event: torch.cuda.Event | None = None


def _free_memory(device: torch.device) -> int:
    """同步 + 清缓存后，当前还能用的显存字节数。"""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return get_free_memory(device)


def _estimate_num_pages(
    config: EngineConfig,
    free_before: int,
    free_after: int,
) -> int:
    """按显存预算计算 KV 池页数。

    available = memory_ratio * 加载模型前的空闲显存 - 模型本身占用
    num_pages = available // 每页 KV 大小
    """
    model_config = config.model_config
    _, local_kv_heads = DistributedInfo(config.tp_size, config.tp_rank).local_heads(
        model_config.num_qo_heads, model_config.num_kv_heads
    )
    cache_per_page = (
        2  # K + V
        * model_config.head_dim
        * local_kv_heads
        * config.page_size
        * config.dtype.itemsize
        * model_config.num_layers
    )
    model_memory = max(0, free_before - free_after)
    available = int(config.memory_ratio * free_before) - model_memory
    # 全部可用显存比例按全部算
    num_pages = available // cache_per_page

    assert num_pages > 1, (
        "显存不够放下 KV cache："
        f"available={available}, cache_per_page={cache_per_page}"
    )
    return num_pages


class Engine:
    """一个 rank 的推理引擎；TP>1 时由调用方协调相同请求与批次。"""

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
        num_pages: int | None = None,
        cuda_graph_bs: list[int] | None = None,
        cuda_graph_max_bs: int | None = 0,
    ) -> None:
        # torch.device("cuda") 没有 index；CUDA API 需要 cuda:0
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
#       获取显卡信息

        self.tp_info = get_distributed_info()
        validate_process_group(self.tp_info)
        # 未声明分片布局的普通 callable 按复制模型处理。
        if getattr(model, "_tp_info", DistributedInfo()) != self.tp_info:
            raise RuntimeError("模型构造时的 TP 布局与 Engine 不匹配")
        local_kv_heads = config.num_kv_heads
        if self.tp_info.tp_size > 1:
            _, local_kv_heads = self.tp_info.local_heads(config.num_qo_heads, config.num_kv_heads)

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

        # 每个请求最多需要多少页（只是容量估算，不代表预先分配）。
        pages_per_req = math.ceil(max_seq_len / page_size)
        default_pages = max_running_req * pages_per_req
        self.num_pages = (
            default_pages if num_pages is None else num_pages
        )#没写就用估算的最大需要页数

        # 公开构造器也可绕过 from_config 单独调用，不能绕过全组容量协商。
        if self.tp_info.tp_size > 1:
            pages = torch.tensor(self.num_pages, dtype=torch.int64, device=device)
            all_reduce(pages, op=torch.distributed.ReduceOp.MIN)
            self.num_pages = int(pages.item())
        assert self.num_pages >= 1

        # 多留 1 页给 dummy（M6 的 CUDA graph 需要一个永远有效的地址）。
        pool_pages = self.num_pages + 1 #pool中最大可能数量

        # page_table 的列数要按页对齐：allocate_paged 会写到页边界，
        # 如果 max_seq_len 不是 page_size 的倍数会越界。
        aligned_seq_len = pages_per_req * page_size
        # token长度，按页对齐

        ctx = Context(page_size=page_size)
        ctx.kv_cache = MHAKVCache(
            num_kv_heads=local_kv_heads,
            num_layers=config.num_layers,
            head_dim=config.head_dim,
            num_pages=pool_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
        )
        ctx.attn_backend = TorchRefBackend()

        # M5 起 page_table 不再预填：由 CacheManager 按需分配页并写入。
        page_table = torch.zeros(
            (max_running_req + 1, aligned_seq_len),
            dtype=torch.int32,
            device=device,
        )#表矩阵-- page_table大小不变，只想显存动态确定，可复用之前kv

        # dummy 行全部指向池子最后一个位置（dummy 页的最后一个槽位）。
        page_table[max_running_req].fill_(pool_pages * page_size - 1)
        ctx.page_table = page_table#最后一页填无效值留空

        set_global_ctx(ctx)

        self.ctx = ctx
        self.page_table = page_table
        self.sampler = Sampler(device=device, vocab_size=config.vocab_size)
        #请求上下文状态/分页显存/采样器

        # dummy 请求：CUDA graph 补齐 batch 时用；M6 先建好，图关闭时不会跑。
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.long),
            table_idx=max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=SamplingParams(),
        )

        # 计算 stream：forward/采样/D2H 都放在这里，和调度 CPU 侧重叠
        self.stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda"
            else None
        )
        free_memory = (
            get_free_memory(device) if device.type == "cuda" else 0
        )
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=device,
            model=model,
            attn_backend=ctx.attn_backend,
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
            max_seq_len=aligned_seq_len,
            vocab_size=config.vocab_size,
            dummy_req=self.dummy_req,
            dtype=dtype,
        )
        # 图

    @classmethod
    def from_config(cls, config: EngineConfig) -> "Engine":
        """按 EngineConfig 完成：建模型 -> 加载权重 -> 算页数 -> 建 Engine。"""
        from minisgl.layers import set_rope_device
        from minisgl.models import create_model, load_weight

        info = DistributedInfo(config.tp_size, config.tp_rank)
        if info != get_distributed_info():
            raise RuntimeError("EngineConfig 与当前 DistributedInfo 不匹配")
        validate_process_group(info)
        device = config.device
        if device.type == "cuda":
            if device.index is None:
                device = torch.device(
                    "cuda", torch.cuda.current_device()
                )
            torch.cuda.set_device(device)
        torch.manual_seed(42)#设定全局seed

        # RoPE 缓存在 meta 设备下无法创建，必须先指定真实设备
        set_rope_device(device)#必须建出两处空间
        

        free_before = (
            _free_memory(device) if device.type == "cuda" else 0
        )#清理后

        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(config.dtype)#统一格式
        try:
            # meta 设备只建形状，不真正分配显存---只建骨架
            with torch.device("meta"):
                model = create_model(config.model_config)
        finally:
            torch.set_default_dtype(old_dtype)#恢复默认

        model.load_state_dict(
            dict(load_weight(config.model_path, device, model_config=config.model_config))
        )

        free_after = (
            _free_memory(device) if device.type == "cuda" else 0
        )
        num_pages = (
            config.num_pages
            if config.num_pages is not None
            else _estimate_num_pages(config, free_before, free_after)
        )

        # 工厂要先协调页数再裁剪 max_seq_len；公开构造器也会独立协商容量。
        # 调度器在各 rank 执行相同决策，以最紧张的卡为准。
        if info.tp_size > 1:
            pages = torch.tensor(num_pages, dtype=torch.int64, device=device)
            all_reduce(pages, op=torch.distributed.ReduceOp.MIN)
            num_pages = int(pages.item())

        max_seq_len = (
            config.max_seq_len
            if config.max_seq_len is not None
            else config.max_position
        )
        max_seq_len = min(max_seq_len, num_pages * config.page_size)
        assert max_seq_len >= 1, "KV cache 太小，放不下一个 token"

        engine = cls(
            model,
            config.model_config,
            device=device,
            dtype=config.dtype,
            page_size=config.page_size,
            max_running_req=config.max_running_req,
            max_seq_len=max_seq_len,
            num_pages=num_pages,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
        )
        engine.engine_config = config
        return engine

# 旧版本：CPU 必须拿到 token 值才能构造下一步 → 必须同步等 D2H。
# 新版本：CPU 只需要知道token 会存放在哪，
# 把“读这个地址”的活排进 GPU 队列 → 值由前一步的 GPU kernel 在队列里填好。

# 提前一点让cpu构造下一步的张量，调度请求，然后gpu再填具体值


    def forward_batch_async(
        self,
        batch: Batch,
        args: BatchSamplingArgs,
        *,
        token_pool: torch.Tensor | None = None,
        out_slots: torch.Tensor | None = None,
        wait_event: torch.cuda.Event | None = None,
    ) -> ForwardOutput:
        """提交 forward、采样与异步拷贝，不在返回前同步读取 CPU 结果。

        Python forward 本身仍会执行；其中可能有后端内部的隐式同步。
        这里的“异步”不是保证函数零等待，而是把结果等待延后到 event。

        - `token_pool` + `out_slots`：把采样出的 token 写到 GPU token pool，
          下一步调度不再依赖 CPU 侧 `req.input_ids`；
        - `wait_event`：在计算 stream 上等上一次的 token pool 写入完成；
        - 返回值里的 `copy_done_event` 在 D2H 拷贝完成后触发。
        """
        use_cuda = self.device.type == "cuda"
        parent_stream = (
            torch.cuda.current_stream(self.device) if use_cuda else None
        )

        if use_cuda:
            assert self.stream is not None
            # 本 batch 的输入/页表是在父 stream 上准备的，先让计算 stream 等它
            self.stream.wait_stream(parent_stream)
            if wait_event is not None:
                self.stream.wait_event(wait_event)
            # wait_stream 只保证计算顺序，不保证张量内存的寿命。
            # 所有跨 stream 输入都要通知 allocator 延后复用，不能要求
            # 调用方在异步返回后仍持有 Batch / 参数 / 索引的 Python 引用。
            # 当前 torch_ref metadata 的张量字段是 last_indices；其余为列表/标量。
            inputs = (
                batch.input_ids, batch.positions, batch.out_loc,
                *vars(batch.attn_metadata).values(),
                token_pool, out_slots, args.temperatures, args.top_k, args.top_p,
            )
            for tensor in inputs:
                if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                    tensor.record_stream(self.stream)
            stream_ctx = torch.cuda.stream(self.stream)
        else:
            stream_ctx = nullcontext()

        with stream_ctx:
            # forward 期间把 batch 挂到全局 Context 上，
            # AttentionLayer 通过 get_global_ctx().batch 取 positions 等。
            with self.ctx.forward_batch(batch):
                if self.graph_runner.can_use_cuda_graph(batch):
                    logits = self.graph_runner.replay(batch)
                else:
                    logits = self.model()

            # 推进长度：cached_len = 旧 device_len, device_len += 1
            for req in batch.reqs:
                req.complete_one()

            # 只有 rank 0 抽签；其他 rank 即使 RNG 不同也必须使用同一 token。
            if self.tp_info.tp_rank == 0:
                next_tokens_gpu = self.sampler.sample(
                    logits[: batch.size], args
                ).to(torch.int32)
            else:
                next_tokens_gpu = torch.empty(batch.size, dtype=torch.int32, device=self.device)
            broadcast(next_tokens_gpu)

            # 关键：把下一步 decode 的输入 token 写回 GPU token pool。
            # 调度器之后直接从 token pool 取输入，不需要等 CPU 结果。
            if token_pool is not None and out_slots is not None:
                token_pool.view(-1)[out_slots] = next_tokens_gpu

            if use_cuda:
                next_tokens_cpu = torch.empty(
                    next_tokens_gpu.shape,
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                )
                next_tokens_cpu.copy_(
                    next_tokens_gpu, non_blocking=True
                )
                copy_done_event = torch.cuda.Event()
                copy_done_event.record(self.stream)
            else:
                next_tokens_cpu = next_tokens_gpu.cpu()
                copy_done_event = None

        return ForwardOutput(
            next_tokens_gpu, next_tokens_cpu, copy_done_event
        )

    def forward_batch(
        self,
        batch: Batch,
        args: BatchSamplingArgs,
    ) -> ForwardOutput:
        """同步版本：提交后等 GPU 完成，返回可读的 CPU token。"""
        output = self.forward_batch_async(batch, args)
        if output.copy_done_event is not None:
            output.copy_done_event.synchronize()
        return output


__all__ = ["Engine", "ForwardOutput"]
