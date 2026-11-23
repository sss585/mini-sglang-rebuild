"""tokenizer / detokenizer（M7）。

M7 先提供进程内使用的两个 manager：

- `TokenizeManager`：文本 -> token ids；
- `DetokenizeManager`：token ids -> 增量文本。

后续再包成独立 worker 进程。
"""

from __future__ import annotations

from .detokenize import DecodeStatus, DetokenizeManager
from .tokenize import TokenizeManager


def load_tokenizer(model_path: str):
    """加载本地 HF tokenizer（离线）。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_path, local_files_only=True
    )


__all__ = [
    "load_tokenizer",
    "TokenizeManager",
    "DetokenizeManager",
    "DecodeStatus",
]
