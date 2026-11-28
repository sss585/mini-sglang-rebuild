"""多进程 worker：scheduler / tokenizer / detokenizer（M7）。

进程拓扑：

    frontend (Service)
       │ TokenizeMsg
       ▼
    tokenizer ──UserMsg──> scheduler
                            │ DetokenizeMsg
                            ▼
                        detokenizer ──UserReply──> frontend

每个 worker 自己 bind/connect ZMQ 地址，通过 ack_queue 通知父进程“已就绪”。
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import replace

from minisgl.message import (
    AbortBackendMsg,
    AbortMsg,
    BaseBackendMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchBackendMsg,
    BatchTokenizerMsg,
    DetokenizeMsg,
    ExitMsg,
    ExitTokenizerMsg,
    TokenizeMsg,
    UserMsg,
    UserReply,
)
from minisgl.utils import ZmqPullQueue, ZmqPushQueue


def _unwrap_backend(msg: BaseBackendMsg):
    if isinstance(msg, BatchBackendMsg):#内存[A,B,C]
        return msg.data
    return [msg]#批发与单挑统一格式


def _unwrap_tokenizer(msg: BaseTokenizerMsg):
    if isinstance(msg, BatchTokenizerMsg):
        return msg.data
    return [msg]


def tokenizer_worker(
    *,#没意义，强制后面按关键字传
    model_path: str,
    addr: str,
    backend_addr: str,
    ack_queue: mp.Queue,
) -> None:
    """TokenizeMsg -> UserMsg；Abort -> AbortBackendMsg。"""
    from minisgl.tokenizer import TokenizeManager, load_tokenizer

    tokenizer = load_tokenizer(model_path)
    manager = TokenizeManager(tokenizer)

    recv = ZmqPullQueue(
        addr, create=False, decoder=BaseTokenizerMsg.decoder
    )
    send = ZmqPushQueue(
        backend_addr, create=False, encoder=BaseBackendMsg.encoder
    )

    ack_queue.put("tokenizer ready")
    try:
        while True:
            for msg in _unwrap_tokenizer(recv.get()):
                if isinstance(msg, TokenizeMsg):
                    input_ids = manager.tokenize([msg])[0]
                    send.put(
                        UserMsg(
                            uid=msg.uid,
                            input_ids=input_ids,
                            sampling_params=msg.sampling_params,
                        )
                    )
                elif isinstance(msg, AbortMsg):
                    send.put(AbortBackendMsg(uid=msg.uid))
                elif isinstance(msg, ExitTokenizerMsg):
                    send.put(ExitMsg())
                    return
                else:
                    raise TypeError(f"Unknown tokenizer msg: {type(msg)}")
    finally:
        recv.stop()
        send.stop()


def detokenize_worker(
    *,
    model_path: str,
    addr: str,
    frontend_addr: str,
    ack_queue: mp.Queue,
) -> None:
    """DetokenizeMsg -> UserReply（增量文本）。"""
    from minisgl.tokenizer import DetokenizeManager, load_tokenizer

    tokenizer = load_tokenizer(model_path)
    manager = DetokenizeManager(tokenizer)

    recv = ZmqPullQueue(
        addr, create=True, decoder=BaseTokenizerMsg.decoder
    )
    send = ZmqPushQueue(
        frontend_addr, create=False, encoder=BaseFrontendMsg.encoder
    )

    ack_queue.put("detokenizer ready")#队列信息
    try:
        while True:
            msg = recv.get()
            if isinstance(msg, ExitTokenizerMsg):
                return
            if not isinstance(msg, DetokenizeMsg):
                raise TypeError(f"Unknown detokenize msg: {type(msg)}")

            text = manager.detokenize([msg])[0]
            send.put(
                UserReply(
                    uid=msg.uid,
                    incremental_output=text,
                    finished=msg.finished,
                )
            )
    finally:
        recv.stop()
        send.stop()


def scheduler_worker(
    *,
    engine_config,
    backend_addr: str,
    detok_addr: str,
    ack_queue: mp.Queue,
) -> None:
    """接收 UserMsg，驱动 Scheduler，发送 DetokenizeMsg。"""
    from minisgl.engine import Engine
    from minisgl.scheduler import Scheduler, SchedulerConfig
    from minisgl.tokenizer import load_tokenizer

    # scheduler 只需要 eos id；tokenizer 很轻
    eos_token_id = load_tokenizer(
        engine_config.model_path
    ).eos_token_id

    engine = Engine.from_config(engine_config)
    scheduler = Scheduler(
        engine,
        SchedulerConfig(eos_token_id=eos_token_id),
    )

    recv = ZmqPullQueue(
        backend_addr, create=True, decoder=BaseBackendMsg.decoder
    )
    send = ZmqPushQueue(
        detok_addr, create=False, encoder=BaseTokenizerMsg.encoder
    )

    ack_queue.put("scheduler ready")
    should_exit = False

    try:
        while True:
            while not recv.empty():
                raw_msg = recv.get()
                for msg in _unwrap_backend(raw_msg):
                    if isinstance(msg, UserMsg):
                        room = (
                            engine.max_seq_len - msg.input_ids.numel()
                        )
                        if room <= 0:
                            # prompt 超过模型最大长度，直接忽略
                            continue
                        params = msg.sampling_params
                        if params.max_tokens > room:
                            params = replace(
                                params, max_tokens=room
                            )
                        scheduler.add_request(
                            msg.input_ids,
                            params,
                            uid=msg.uid,
                        )
                    elif isinstance(msg, AbortBackendMsg):
                        # M7 先不支持真正取消
                        pass
                    elif isinstance(msg, ExitMsg):
                        should_exit = True
                    else:
                        raise TypeError(f"Unknown backend msg: {type(msg)}")

            if should_exit:
                send.put(ExitTokenizerMsg())
                return

            if scheduler.runnable:
                results = (
                    scheduler.overlap_loop()
                    if scheduler.overlap_enabled
                    else scheduler.normal_loop()
                   )
                
                if results:
                    for uid, token, finished in results:
                        send.put(
                            DetokenizeMsg(
                                uid=uid,
                                next_token=token,
                                finished=finished,
                            )
                        )
            else:
                # 没有请求时让出 CPU，避免忙等
                time.sleep(0.001)
    finally:
        recv.stop()
        send.stop()
        engine.graph_runner.destroy_cuda_graphs()


__all__ = [
    "tokenizer_worker",
    "detokenize_worker",
    "scheduler_worker",
]
