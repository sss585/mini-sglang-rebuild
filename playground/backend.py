#!/usr/bin/env python3
"""控制面练习用的计算后端。

控制逻辑只依赖 Backend 协议，不关心底下是假模型还是真 GPU：

    token, cache = backend.prefill(prompt)      # 一次算完 prompt
    token, cache = backend.decode(token, cache) # 每步算 1 个 token

- HFBackend：真实 Qwen3-0.6B（transformers），用于实测和正确性对照。
- FakeBackend：确定性假模型，只用于控制逻辑的单元测试，不产生真实语义。

到阶段 B 时，这个协议会被换成你自己的 Engine.forward_batch。
"""

from __future__ import annotations

from typing import Protocol


class Backend(Protocol):
    eos_token_id: int

    def prefill(self, input_ids: list[int]) -> tuple[int, object]:
        """算完整个 prompt，返回第一个生成 token 和 KV cache。"""
        ...

    def decode(self, token: int, cache: object) -> tuple[int, object]:
        """用上一步的 token 和 cache，返回下一个 token 和新 cache。"""
        ...


class FakeBackend:
    """确定性假模型：不读语义，只让控制逻辑可复现。"""

    eos_token_id = -1

    def prefill(self, input_ids: list[int]) -> tuple[int, object]:
        return self._next(input_ids[-1]), None

    def decode(self, token: int, cache: object) -> tuple[int, object]:
        return self._next(token), None

    @staticmethod
    def _next(token: int) -> int:
        return (token * 7 + 1) % 100


class HFBackend:
    """真实 Qwen3-0.6B 后端，greedy 解码。"""

    def __init__(self, model: str = "Qwen/Qwen3-0.6B", dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=getattr(torch, dtype),
            device_map="cuda",
        ).eval()
        self.device = "cuda"
        self.eos_token_id = self.tokenizer.eos_token_id

    def _next_token(self, logits) -> int:
        return int(self.torch.argmax(logits[0, -1]).item())

    def prefill(self, input_ids: list[int]) -> tuple[int, object]:
        torch = self.torch
        with torch.inference_mode():
            out = self.model(
                torch.tensor([input_ids], device=self.device),
                use_cache=True,
            )
        return self._next_token(out.logits), out.past_key_values

    def decode(self, token: int, cache: object) -> tuple[int, object]:
        torch = self.torch
        with torch.inference_mode():
            out = self.model(
                torch.tensor([[token]], device=self.device),
                past_key_values=cache,
                use_cache=True,
            )
        return self._next_token(out.logits), out.past_key_values
