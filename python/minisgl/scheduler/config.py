"""调度器配置（M4）。

M3 的调度参数直接写在 `Scheduler.__init__` 里；M4 开始多起来
（token budget、EOS、prefill/decode 优先级），统一收进一个 dataclass。

字段说明
========

- `max_extend_tokens`：一个 prefill step 最多算多少个新 token。
  长 prompt 会被切成多个不超过这个值的 chunk，跨 step 完成。
  它也是 M4 "chunked prefill" 的核心预算。

- `eos_token_id`：命中就提前结束。None 表示不按 EOS 停，
  只按 `max_tokens` 停。

- `decode_first`：调度策略开关。
  - False（默认，原仓库行为）：prefill 优先；
  - True：running 请求优先 decode。
  两种策略各有取舍，M4 的口述题会讨论。

- `cache_type`：前缀缓存实现。
  - "radix"（默认）：Radix tree，支持共享前缀和 LRU 淘汰；
  - "naive"：不复用前缀，作为对照 baseline。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulerConfig:
    max_extend_tokens: int = 8192
    eos_token_id: int | None = None
    decode_first: bool = False
    cache_type: str = "radix"

    def __post_init__(self) -> None:
        assert self.max_extend_tokens > 0, "max_extend_tokens 必须为正数"
        assert self.cache_type in ("radix", "naive"), (
            f"Unknown cache_type: {self.cache_type}"
        )


__all__ = ["SchedulerConfig"]
