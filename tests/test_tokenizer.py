"""M7: TokenizeManager / DetokenizeManager（不需要 GPU）。

运行：
    scripts/run_rebuild.sh tests/test_tokenizer.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from _model import MODEL_PATH
from minisgl.core import SamplingParams
from minisgl.message import DetokenizeMsg, TokenizeMsg
from minisgl.tokenizer import (
    DetokenizeManager,
    TokenizeManager,
    load_tokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
REF_TOKENS = ROOT / "oracle/out/hf.json"


def test_tokenize_matches_hf() -> None:
    tokenizer = load_tokenizer(MODEL_PATH)
    manager = TokenizeManager(tokenizer)
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    ids = manager.tokenize(
        [
            TokenizeMsg(
                uid=0,
                text=hf["prompt"],
                sampling_params=SamplingParams(),
            )
        ]
    )[0]

    print(f"  ours = {ids.tolist()}")
    print(f"  hf   = {hf['input_ids']}")
    assert ids.tolist() == hf["input_ids"]


def test_detokenize_streaming_matches_full_decode() -> None:
    tokenizer = load_tokenizer(MODEL_PATH)
    manager = DetokenizeManager(tokenizer)
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    ids = hf["output_ids"]
    pieces = []
    for i, token in enumerate(ids):
        pieces.extend(
            manager.detokenize(
                [
                    DetokenizeMsg(
                        uid=0,
                        next_token=int(token),
                        finished=i == len(ids) - 1,
                    )
                ]
            )
        )

    streamed = "".join(pieces)
    expected = tokenizer.decode(ids, skip_special_tokens=False)
    print(f"  streamed = {streamed!r}")
    print(f"  expected = {expected!r}")
    assert streamed == expected == hf["text"]


def test_eos_is_not_in_output() -> None:
    tokenizer = load_tokenizer(MODEL_PATH)
    manager = DetokenizeManager(tokenizer)
    eos = tokenizer.eos_token_id
    assert eos is not None

    pieces = manager.detokenize(
        [DetokenizeMsg(uid=1, next_token=12095, finished=False)]
    )
    pieces += manager.detokenize(
        [DetokenizeMsg(uid=1, next_token=eos, finished=True)]
    )

    text = "".join(pieces)
    expected = tokenizer.decode([12095], skip_special_tokens=False)
    print(f"  text = {text!r}")
    assert text == expected
    assert 1 not in manager.status_map


class FakeTokenizer:
    """只用于验证 UTF-8 半字符的 hold 逻辑。"""

    eos_token_id = 99

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        # [1] 模拟“半个字符”，[1, 2] 拼完整
        if ids == [1]:
            return "中�"
        if ids == [1, 2]:
            return "中"
        return "".join(chr(i) for i in ids)


def test_replacement_char_is_held_until_complete() -> None:
    manager = DetokenizeManager(FakeTokenizer())

    first = manager.detokenize(
        [DetokenizeMsg(uid=0, next_token=1, finished=False)]
    )
    assert first == [""]   # 半个字符，先不发

    second = manager.detokenize(
        [DetokenizeMsg(uid=0, next_token=2, finished=True)]
    )
    assert second == [""] or second == ["中"]

    # 更直接的断言：两次输出拼起来不应该包含替换字符
    combined = "".join(first + second)
    assert "�" not in combined


def main() -> None:
    test_tokenize_matches_hf()
    test_detokenize_streaming_matches_full_decode()
    test_eos_is_not_in_output()
    test_replacement_char_is_held_until_complete()
    print("ALL PASS")


if __name__ == "__main__":
    main()
