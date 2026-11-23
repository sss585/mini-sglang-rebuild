"""M7: 消息 dataclass 与序列化 roundtrip（不需要 GPU）。

运行：
    scripts/run_rebuild.sh tests/test_message.py
"""

from __future__ import annotations

import torch

from minisgl.core import SamplingParams
from minisgl.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchBackendMsg,
    BatchFrontendMsg,
    DetokenizeMsg,
    ExitMsg,
    TokenizeMsg,
    UserMsg,
    UserReply,
)


def test_user_msg_roundtrip() -> None:
    msg = UserMsg(
        uid=7,
        input_ids=torch.tensor([1, 2, 3], dtype=torch.int64),
        sampling_params=SamplingParams(
            temperature=0.8, top_k=5, max_tokens=9
        ),
    )

    data = msg.encoder()
    restored = BaseBackendMsg.decoder(data)

    assert isinstance(restored, UserMsg)
    assert restored.uid == 7
    assert torch.equal(restored.input_ids, msg.input_ids)
    assert restored.input_ids.dtype == torch.int64
    assert restored.sampling_params == msg.sampling_params


def test_batch_backend_roundtrip() -> None:
    batch = BatchBackendMsg(
        data=[
            UserMsg(
                uid=0,
                input_ids=torch.tensor([10, 11], dtype=torch.int64),
                sampling_params=SamplingParams(max_tokens=4),
            ),
            ExitMsg(),
        ]
    )

    restored = BaseBackendMsg.decoder(batch.encoder())

    assert isinstance(restored, BatchBackendMsg)
    assert len(restored.data) == 2
    assert isinstance(restored.data[0], UserMsg)
    assert isinstance(restored.data[1], ExitMsg)
    assert torch.equal(
        restored.data[0].input_ids, torch.tensor([10, 11])
    )


def test_frontend_roundtrip() -> None:
    msg = UserReply(uid=3, incremental_output="hello", finished=False)
    restored = BaseFrontendMsg.decoder(BaseFrontendMsg.encoder(msg))

    assert isinstance(restored, UserReply)
    assert restored.uid == 3
    assert restored.incremental_output == "hello"
    assert restored.finished is False

    batch = BatchFrontendMsg(data=[msg, UserReply(1, "x", True)])
    restored_batch = BaseFrontendMsg.decoder(BaseFrontendMsg.encoder(batch))
    assert isinstance(restored_batch, BatchFrontendMsg)
    assert len(restored_batch.data) == 2


def test_tokenizer_messages_roundtrip() -> None:
    tokenize = TokenizeMsg(
        uid=1,
        text="hello",
        sampling_params=SamplingParams(max_tokens=2),
    )
    restored = BaseTokenizerMsg.decoder(BaseTokenizerMsg.encoder(tokenize))
    assert isinstance(restored, TokenizeMsg)
    assert restored.text == "hello"

    detok = DetokenizeMsg(uid=1, next_token=42, finished=True)
    restored = BaseTokenizerMsg.decoder(BaseTokenizerMsg.encoder(detok))
    assert isinstance(restored, DetokenizeMsg)
    assert restored.next_token == 42
    assert restored.finished is True

    abort = AbortBackendMsg(uid=9)
    restored = BaseBackendMsg.decoder(abort.encoder())
    assert isinstance(restored, AbortBackendMsg)
    assert restored.uid == 9


def test_unknown_type_raises() -> None:
    try:
        BaseBackendMsg.decoder({"__type__": "NotAMessage"})
    except ValueError:
        pass
    else:
        raise AssertionError("未知类型应该抛 ValueError")


def main() -> None:
    test_user_msg_roundtrip()
    test_batch_backend_roundtrip()
    test_frontend_roundtrip()
    test_tokenizer_messages_roundtrip()
    test_unknown_type_raises()
    print("ALL PASS")


if __name__ == "__main__":
    main()
