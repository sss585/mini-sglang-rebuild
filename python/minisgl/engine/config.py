"""Engine 配置（M6）。

M3-M5 的 Engine 由外部传入已经加载好的 model；M6 让 Engine 自己能：

- 读取 HF config；
- 在 meta device 上建模型骨架；
- 加载 safetensors 权重；
- 按剩余显存计算 KV 池页数；
- 配置 page table / dummy page / CUDA graph。

字段说明
========

- `model_path`：本地 HF snapshot 目录（离线模式必须用本地路径）。
- `device`：本 rank 使用的设备。
- `tp_size` / `tp_rank`：必须匹配调用方已初始化的 WORLD TP 布局；不自动启动进程。
- `dtype`：模型和 KV cache 的数据类型。
- `page_size`：KV 页大小。
- `max_running_req`：最大并发请求数，也是 page_table 的行数。
- `max_seq_len`：单条请求最大长度；None 表示用模型的 max_position。
- `memory_ratio`：KV 池最多占“加载模型前空闲显存”的比例。
- `num_pages`：显式指定页数；None 表示按显存自动计算。
- `cuda_graph_bs` / `cuda_graph_max_bs`：CUDA graph 的 batch size 配置。
  `max_bs=0` 表示关闭。当前 torch_ref 后端不支持捕获，会忽略。
- `attention_backend`：目前只有 "torch_ref"。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch

from minisgl.models.config import ModelConfig


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    device: torch.device = torch.device("cuda")
    dtype: torch.dtype = torch.bfloat16
    page_size: int = 1
    max_running_req: int = 8
    max_seq_len: int | None = None
    memory_ratio: float = 0.5
    num_pages: int | None = None
    cuda_graph_bs: list[int] | None = None
    cuda_graph_max_bs: int | None = 0
    attention_backend: str = "torch_ref"
    # 调用方先显式建进程组；配置只能匹配它，不能隐式启动其他 rank。
    tp_size: int = 1
    tp_rank: int = 0

    def __post_init__(self) -> None:
        from minisgl.distributed import DistributedInfo
        DistributedInfo(self.tp_size, self.tp_rank)
        assert self.page_size >= 1
        assert self.max_running_req >= 1
        assert 0.0 < self.memory_ratio <= 1.0
        assert self.attention_backend in ("torch_ref",)
        assert self.num_pages is None or self.num_pages >= 1
        assert self.max_seq_len is None or self.max_seq_len >= 1

    @cached_property#会缓存，每次调用返回第一次值---模型不变
    def hf_config(self):
        """读取 HF config；local_files_only 保证离线。"""
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(
            self.model_path, local_files_only=True
        )

    @cached_property
    def model_config(self) -> ModelConfig:
        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_position(self) -> int:
        """模型支持的最大位置。"""
        return self.model_config.rotary_config.max_position


__all__ = ["EngineConfig"]
