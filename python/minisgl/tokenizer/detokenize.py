"""token ids -> 增量文本（M7）。

流式输出最难的是 UTF-8 边界：

    一个中文字符可能被切成多个 token
    只解码前半个 token 时会得到替换字符 "�"

处理办法：

- 每次把该请求已生成的全部 token 重新 decode；
- 只发出“上一次完整文本”之后的新增部分；
- 如果新增部分末尾是 "�"，说明最后一个字符还没拼完，先不发；
- 下一个 token 到达后重新 decode，字符完整了再发。

这样做比维护复杂的 token/字符偏移简单，代价是每次多 decode 一次。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from minisgl.message import DetokenizeMsg

REPLACEMENT_CHAR = "�"


@dataclass
class DecodeStatus:
    token_ids: List[int]
    decoded_str: str   # 上一次完整 decode 的结果


class DetokenizeManager:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id
        self.status_map: Dict[int, DecodeStatus] = {}

    def detokenize(self, msgs: List[DetokenizeMsg]) -> List[str]:
        replies: List[str] = []

        for msg in msgs:
            status = self.status_map.get(msg.uid)
            if status is None:
                status = DecodeStatus(token_ids=[], decoded_str="")
                self.status_map[msg.uid] = status

            # EOS 本身不进入输出文本
            is_eos = msg.next_token == self.eos_token_id
            if not (msg.finished and is_eos):
                status.token_ids.append(msg.next_token)

            full_text = self.tokenizer.decode(
                status.token_ids, skip_special_tokens=False
            )
            new_text = full_text[len(status.decoded_str) :]

            if not msg.finished and new_text.endswith(REPLACEMENT_CHAR):
                # 最后一个字符还没拼完整，先不更新已发送文本
                replies.append("")
                continue

            status.decoded_str = full_text
            replies.append(new_text)

            if msg.finished:
                del self.status_map[msg.uid]

        return replies


__all__ = ["DetokenizeManager", "DecodeStatus"]
