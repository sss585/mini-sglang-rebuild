"""文本 -> token ids（M7）。"""

from __future__ import annotations

from typing import Dict, List

import torch

from minisgl.message import TokenizeMsg


class TokenizeManager:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def tokenize(self, msgs: List[TokenizeMsg]) -> List[torch.Tensor]:
        results: List[torch.Tensor] = []
        for msg in msgs:
            prompt = self._to_prompt_text(msg.text)
            input_ids = self.tokenizer.encode(
                prompt, return_tensors="pt"#pt---pytorch tensor
            )#转token
            results.append(input_ids.view(-1).to(torch.long))
            # long统一格式，view创造某个形状的视图，-1表示全部展开成一维
        return results

    def _to_prompt_text(
        self,
        text: str | List[Dict[str, str]],
    ) -> str:
        if isinstance(text, str):
            return text
        # OpenAI 风格的 messages 列表 -> chat template （模板）文本
        prompt = self.tokenizer.apply_chat_template(
            text,
            tokenize=False,
            add_generation_prompt=True,
        )#拆解成str
        assert isinstance(prompt, str)
        return prompt


__all__ = ["TokenizeManager"]
