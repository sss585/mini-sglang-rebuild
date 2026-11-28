"""ZMQ 进程间队列（M7）。
进程间通信队列
为什么用 ZMQ（socket方式） 而不是 multiprocessing.Queue：（自带，父子/兄弟进程之间）

- 可以和 spawn 进程之外的进程/语言通信；
- bind/connect 与进程启动顺序解耦；
- 可以扩展成 PUB/SUB（多 rank 广播）；发布订阅模式
- 消息是 bytes，序列化格式自己控制。

M7 只用 PUSH/PULL：---通信工具

    PUSH --connect--> PULL (bind)
"""

from __future__ import annotations

from typing import Callable, Dict, Generic, TypeVar

import msgpack
import zmq

T = TypeVar("T")


def pack_message(encoder: Callable[[T], Dict], obj: T) -> bytes:
    return msgpack.packb(encoder(obj), use_bin_type=True)


def unpack_message(decoder: Callable[[Dict], T], raw: bytes) -> T:
    return decoder(msgpack.unpackb(raw, raw=False))


class ZmqPushQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        encoder: Callable[[T], Dict],
    ) -> None:
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUSH)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, 0)
        if create:#区分作用
            self.socket.bind(addr)#占据
        else:
            self.socket.connect(addr)
        self.encoder = encoder

    def put(self, obj: T) -> None:
        self.socket.send(pack_message(self.encoder, obj), copy=False)

    def stop(self) -> None:
        self.socket.close()
        self.context.term()#terminate


class ZmqPullQueue(Generic[T]):
    def __init__(
        self,
        addr: str,
        create: bool,
        decoder: Callable[[Dict], T],
    ) -> None:
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PULL)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVHWM, 0)
        if create:
            self.socket.bind(addr)
        else:
            self.socket.connect(addr)
        self.decoder = decoder

    def get(self, timeout_ms: int | None = None) -> T:
        if timeout_ms is not None:
            if self.socket.poll(timeout_ms) == 0:
                raise TimeoutError("ZMQ receive timeout")
        raw = self.socket.recv()
        return unpack_message(self.decoder, raw)

    def empty(self) -> bool:
        return self.socket.poll(0) == 0

    def stop(self) -> None:
        self.socket.close()
        self.context.term()


# M9：ZMQ 负责请求消息；torch.distributed 负责模型张量的集合通信。
# 两者不是同一条通信通道。仅销毁本模块自己创建的进程组。
_owns_process_group = False


def init_distributed(info, *, init_method: str, backend: str = "gloo") -> None:
    """调用方先设置当前 CUDA 设备，再用 NCCL 初始化；CPU 测试使用 Gloo。

    init_method 可以是 file:///... 或 env://。每个 rank 都必须调用，
    并传入一致的 tp_size、互不重复的 tp_rank。
    """
    from datetime import timedelta
    import torch.distributed as dist
    from minisgl.distributed import set_distributed_info, validate_process_group

    global _owns_process_group
    if dist.is_initialized():
        validate_process_group(info)
    else:
        dist.init_process_group(
            backend=backend, init_method=init_method,
            rank=info.tp_rank, world_size=info.tp_size,
            timeout=timedelta(seconds=60),
        )
        _owns_process_group = True
    set_distributed_info(info)


def destroy_distributed() -> None:
    """归还自己拥有的通信资源；外部建立的组仍由外部负责销毁。"""
    import torch.distributed as dist
    from minisgl.distributed import DistributedInfo, set_distributed_info

    global _owns_process_group
    if _owns_process_group and dist.is_initialized():
        dist.destroy_process_group()
    _owns_process_group = False
    set_distributed_info(DistributedInfo())


__all__ = [
    "init_distributed",
    "destroy_distributed",
    "ZmqPushQueue",
    "ZmqPullQueue",
    "pack_message",
    "unpack_message",
]
