"""前端 Service：拉起 tokenizer / scheduler / detokenizer 三个进程（M7）。

    Service.generate("prompt", params)
        -> TokenizeMsg
        -> tokenizer 进程
        -> UserMsg
        -> scheduler 进程（跑模型）
        -> DetokenizeMsg
        -> detokenizer 进程
        -> UserReply（增量文本）

ZMQ 地址使用 ipc，每个 Service 实例用随机前缀，避免冲突。
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import uuid
from dataclasses import replace
from typing import Dict, Iterator, List, Tuple

from minisgl.core import SamplingParams
from minisgl.engine import EngineConfig
from minisgl.message import (
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchFrontendMsg,
    ExitTokenizerMsg,
    TokenizeMsg,
    UserReply,
)
from minisgl.utils import ZmqPullQueue, ZmqPushQueue

from .workers import detokenize_worker, scheduler_worker, tokenizer_worker


class Service:
    def __init__(
        self,
        model_path: str,
        engine_config: EngineConfig | None = None,
        *,
        startup_timeout: float = 300.0,
    ) -> None:
        if engine_config is None:
            engine_config = EngineConfig(model_path=model_path)
        assert engine_config.model_path == model_path

        self.model_path = model_path
        self.engine_config = engine_config
        self._next_uid = 0
        self._closed = False
        # M7 先串行化请求；ZMQ socket 不是线程安全的
        self._lock = threading.RLock()
        #Rlock可重入锁，防止后续兼容接口自死锁

        prefix = uuid.uuid4().hex#service 多进程启动
        # ipc只需要地址唯一即可，不需要和tcp一样抢端口
        # 单机多进程
        self.tokenizer_addr = f"ipc:///tmp/minisgl_{prefix}_tok"
        self.backend_addr = f"ipc:///tmp/minisgl_{prefix}_backend"
        self.detok_addr = f"ipc:///tmp/minisgl_{prefix}_detok"
        self.frontend_addr = f"ipc:///tmp/minisgl_{prefix}_front"

        self._ctx = mp.get_context("spawn")
        self._ack_queue = self._ctx.Queue()
        # mp.get_context("spawn") 
        # spawn选择“启动全新 Python 解释器”的子进程方式---全新，干净但是慢
        # 避免 fork 继承 CUDA/线程/锁状态；用于统一后续方式
        # ctx.Queue() 创建同一套 context 下的进程间队列，创建自己的Queue复用

        # 前端先 bind：tokenizer 连 tokenizer_addr，detokenizer 连 frontend_addr
        self._send_tokenizer = ZmqPushQueue(
            self.tokenizer_addr,
            create=True,
            encoder=BaseTokenizerMsg.encoder,
        )
        self._recv_frontend = ZmqPullQueue(
            self.frontend_addr,
            create=True,
            decoder=BaseFrontendMsg.decoder,
        )

        self._procs: List[mp.Process] = []#统一管理子进程
        self._procs.append(
            self._ctx.Process(
                target=detokenize_worker,
                kwargs={
                    "model_path": model_path,
                    "addr": self.detok_addr,
                    "frontend_addr": self.frontend_addr,
                    "ack_queue": self._ack_queue,
                },
                name="minisgl-detokenizer",
            )
        )
        self._procs.append(
            self._ctx.Process(
                target=tokenizer_worker,
                kwargs={
                    "model_path": model_path,
                    "addr": self.tokenizer_addr,
                    "backend_addr": self.backend_addr,
                    "ack_queue": self._ack_queue,
                },
                name="minisgl-tokenizer",
            )
        )
        self._procs.append(
            self._ctx.Process(
                target=scheduler_worker,
                kwargs={
                    "engine_config": engine_config,
                    "backend_addr": self.backend_addr,
                    "detok_addr": self.detok_addr,
                    "ack_queue": self._ack_queue,
                },
                name="minisgl-scheduler",
            )
        )

        for proc in self._procs:
            proc.start()

        try:
            for _ in range(len(self._procs)):
                self._ack_queue.get(timeout=startup_timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError("Service 启动超时")

    # ------------------------------------------------------------------
    # 生成
    # ------------------------------------------------------------------
    def _normalize_prompts(self, prompts):
        if isinstance(prompts, str):
            return [prompts]
        if isinstance(prompts, list) and prompts and isinstance(
            prompts[0], dict
        ):
            # 单条 chat messages
            return [prompts]
        return list(prompts)
    # 区分str/chat/list

    def generate_stream(
        self,
        prompts,
        sampling_params: SamplingParams
        | List[SamplingParams]
        | None = None,
    ) -> Iterator[Tuple[int, str, bool]]:
        """逐条返回 (uid, 增量文本, 是否结束)。"""
        with self._lock:
            yield from self._generate_stream_impl(
                prompts, sampling_params
            )

    def _generate_stream_impl(
        self,
        prompts,
        sampling_params: SamplingParams
        | List[SamplingParams]
        | None = None,
    ) -> Iterator[Tuple[int, str, bool]]:
        assert not self._closed, "Service 已关闭"

        prompts = self._normalize_prompts(prompts)
        if sampling_params is None:
            sampling_params = SamplingParams()
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        assert len(sampling_params) == len(prompts)

        uids: List[int] = []
        for prompt, params in zip(prompts, sampling_params):
            uid = self._next_uid
            self._next_uid += 1
            uids.append(uid)
            self._send_tokenizer.put(#发送消息
                TokenizeMsg(
                    uid=uid,
                    text=prompt,
                    sampling_params=params,
                )
            )

        pending = set(uids)
        while pending:
            msg = self._recv_frontend.get(timeout_ms=120_000)
            replies = (
                msg.data if isinstance(msg, BatchFrontendMsg) else [msg]
            )#BatchFrontendMsg----batch，批量数据
            for reply in replies:
                assert isinstance(reply, UserReply)#流式生成
                yield reply.uid, reply.incremental_output, reply.finished
                if reply.finished:
                    pending.discard(reply.uid)

    def generate(
        self,
        prompts,
        sampling_params: SamplingParams
        | List[SamplingParams]
        | None = None,
    ) -> List[Dict[str, str]]:
        """非流式：返回每条 prompt 的完整文本。"""
        with self._lock:
            prompts = self._normalize_prompts(prompts)
            texts: Dict[int, str] = {}

            # uid 从当前计数器开始
            base_uid = self._next_uid
            for uid, piece, _finished in self._generate_stream_impl(
                prompts, sampling_params
            ):
                texts[uid] = texts.get(uid, "") + piece

            return [
                {"text": texts.get(base_uid + i, "")}
                for i in range(len(prompts))
            ]

    # ------------------------------------------------------------------
    # 关闭
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        try:
            self._send_tokenizer.put(ExitTokenizerMsg())#发送中止消息
        except Exception:
            pass

        for proc in self._procs:
            proc.join(timeout=20)#关闭子进程---处理组件
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)

        for sock in (self._send_tokenizer, self._recv_frontend):
            try:
                sock.stop()
            except Exception:
                pass

    def __enter__(self) -> "Service":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["Service"]
