"""消息序列化工具（M7）。

多进程之间不能直接传 Python 对象，需要先转成可传输的 dict：

    dataclass -> {"__type__": "UserMsg", "uid": 0, ...}

支持的类型：

- dataclass（消息本身、SamplingParams）；
- list / tuple（转成 list）；
- dict；
- int / float / str / bool / None / bytes；
- 一维 torch.Tensor（转成 dtype + bytes）。

限制
====
  序列化传输---
- 只序列化一维 tensor，够用于 input_ids；
- 不序列化 CUDA tensor：先 `.cpu()`；
- 不特判 bfloat16（numpy 没有 bf16），消息里不放 bf16 张量。
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any, Dict, Type

import numpy as np
import torch


def serialize_type(obj: Any) -> Dict[str, Any]:
    """把一个 dataclass / tensor 转成 dict。"""
    if isinstance(obj, torch.Tensor):#tensor
        assert obj.dim() == 1, "目前只支持一维 tensor"
        assert obj.dtype != torch.bfloat16, "消息里不支持 bf16 tensor"
        tensor = obj.detach().cpu().contiguous()
        # detach去梯度，转到cpu，连续内存
        return {
            "__type__": "Tensor",
            "buffer": tensor.numpy().tobytes(),
            # 张量转数组转byte
            "dtype": str(tensor.dtype),
        }

#   或者dataclass
    assert is_dataclass(obj), f"无法序列化类型: {type(obj)}"
    result: Dict[str, Any] = {"__type__": type(obj).__name__}
    for field in fields(obj):#fields----取出所有声明的字段
        result[field.name] = _serialize_any(getattr(obj, field.name))
        # 根据字段不同，递归序列化每个字段（不同做相应处理）
    return result


def _serialize_any(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _serialize_any(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_any(v) for v in value]
    if isinstance(value, (int, float, str, bool, bytes)) or value is None:
        return value
    return serialize_type(value)#都不是---tensor/class
# {
#     "__type__": "UserMsg",
#     "uid": 7,
#     "input_ids": {
#         "__type__": "Tensor",
#         "buffer": b"\x01\x00...\x02\x00...",
#         "dtype": "torch.int64",
#     },
#     "sampling_params": {
#         "__type__": "SamplingParams",
#         "temperature": 0.8,
#         "top_k": -1,
#         "top_p": 1.0,
#         "ignore_eos": False,
#         "max_tokens": 9,
#     },
# }


def deserialize_type(cls_map: Dict[str, Type], data: Dict[str, Any]) -> Any:
    """把 dict 还原成 dataclass / tensor。"""
    type_name = data["__type__"]

    if type_name == "Tensor":
        dtype_str = data["dtype"].replace("torch.", "")
        # 拆除torch.int64
        np_dtype = getattr(np, dtype_str)#取出np.int64
        array = np.frombuffer(data["buffer"], dtype=np_dtype)
        # byte---numpy
        return torch.from_numpy(array.copy())#numpy---tensor
    # from_numpy 共享 buffer；copy 一份，避免生命周期问题

    cls = cls_map.get(type_name)
    if cls is None:
        raise ValueError(f"未知消息类型: {type_name}")

    kwargs = {
        key: _deserialize_any(cls_map, value)
        for key, value in data.items()
        if key != "__type__"#其余参数，提取反序列
    }
    return cls(**kwargs)


def _deserialize_any(cls_map: Dict[str, Type], data: Any) -> Any:
    if isinstance(data, dict):#递归提取
        if "__type__" in data:
            return deserialize_type(cls_map, data)
        return {k: _deserialize_any(cls_map, v) for k, v in data.items()}
    if isinstance(data, list):
        return [_deserialize_any(cls_map, v) for v in data]
    return data


__all__ = ["serialize_type", "deserialize_type"]
