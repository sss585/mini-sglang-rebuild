"""RoPE（Rotary Position Embedding，旋转位置编码）。

核心思想
========

注意力本身对位置没有感知（把 token 顺序打乱，attention 的结果只是跟着换位置）。
RoPE 在计算 attention 之前，把 q/k 的每一对维度按 token 位置旋转一个角度：

    q' = R(θ_pos) · q
    k' = R(θ_pos) · k

于是 q 和 k 的点积会自然带上"相对位置"的信息：位置差越大，旋转角差越大。

缓存布局
========

为了不每次都重算 cos/sin，预先建一张表：

    _cos_sin_cache: [max_position, head_dim]

    前 head_dim/2 列：cos(pos * inv_freq[i])
    后 head_dim/2 列：sin(pos * inv_freq[i])

这正是 FlashInfer 的 cos_sin_cache 布局（前一半 cos、后一半 sin）。
原仓库也是这么建的。

旋转方式
========

FlashInfer 默认 is_neox=True：把向量分成前后两半，旋转的是
(第 i 维, 第 i + head_dim/2 维) 这一对，而不是相邻两维。

    x1 = x[..., :D/2]
    x2 = x[..., D/2:]
    x1' = x1 * cos - x2 * sin
    x2' = x2 * cos + x1 * sin

HF 的 rotate_half + apply_rotary_pos_emb 用的是同一种布局。
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import torch

from minisgl.layers.base import StateLessOP


def _view_heads(x: torch.Tensor, head_size: int) -> torch.Tensor:
    """把 q/k 统一成 [T, heads, head_size]。

    两种常见布局：
    - [T, heads, head_size]：最后一维就是 head_size，heads 在倒数第二维；
    - [T, heads * head_size]：最后一维是拼接后的多头，heads = 最后一维 / head_size。

    用 x.dim() >= 3 区分：三维及以上才可能已经带 heads 维；
    二维时无法区分"单头 [T, D]"和"[T, H*D]"，统一按后者处理，
    此时 heads = D/head_size（单头时为 1）。
    """
    last = x.shape[-1]
    if x.dim() >= 3 and last == head_size:
        heads = x.shape[-2]
    else:
        heads = last // head_size
    return x.reshape(-1, heads, head_size)


class RotaryEmbedding(StateLessOP):
    """RoPE 运算符。

    继承 StateLessOP：它没有可学习参数。
    cos/sin 缓存是"算出来的常量"，名字以下划线开头，不会进入 state_dict。
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        post_process: None | Callable[[torch.Tensor], torch.Tensor] = None,
    ) -> None:
        super().__init__()

        self.head_size = head_size

        # Qwen3 是全维度旋转（rotary_dim == head_size）。
        # 如果以后遇到只旋转一部分维度的模型，这里需要放宽并调整 forward。
        assert rotary_dim == head_size, "M1 只支持全维度 RoPE"

        # 每一对维度对应一个频率：
        #   inv_freq[i] = 1 / base^(2i / rotary_dim)
        # 高频（靠前）旋转快，低频（靠后）旋转慢。
        inv_freq = 1.0 / (
            base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )

        # post_process 是长上下文缩放（llama3 / yarn）的钩子；
        # Qwen3-0.6B 的 rope_scaling 是 None，所以这里通常不传。
        if post_process is not None:
            inv_freq = post_process(inv_freq)

        # t[i] = i，freqs[pos, j] = pos * inv_freq[j]
        # 形状 [max_position, rotary_dim / 2]
        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # 等价于 einsum("i,j->ij", t, inv_freq)

        cos = freqs.cos()  # [max_pos, D/2]
        sin = freqs.sin()  # [max_pos, D/2]

        # [max_pos, D]：前一半 cos，后一半 sin（FlashInfer 的布局）
        # 下划线开头：BaseOP 不会把它当权重收集。
        self._cos_sin_cache = torch.cat((cos, sin), dim=-1)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按 positions 旋转 query/key。

        形状约定（与 FlashInfer 一致）：
        - positions: [T]
        - query:     [T, num_q_heads, head_size]  或 [T, num_q_heads * head_size]
        - key:       [T, num_kv_heads, head_size] 或 [T, num_kv_heads * head_size]

        返回与输入相同形状的 q/k（新张量，不原地修改）。
        """
        q_shape, k_shape = query.shape, key.shape
        head_size = self.head_size

        # 统一成 [T, heads, head_size]。支持两种输入：
        #   [T, heads, head_size]      -> heads 在倒数第二维
        #   [T, heads * head_size]     -> heads 需要从最后一维推出来
        q = _view_heads(query, head_size)
        k = _view_heads(key, head_size)

        # 缓存应该在模型设备上；如果不在（例如在 CPU 建好后搬到 GPU），
        # 只搬一次，之后复用。
        if self._cos_sin_cache.device != query.device:
            self._cos_sin_cache = self._cos_sin_cache.to(query.device)
        cache = self._cos_sin_cache

        # 按位置取出对应的行：[T, D]
        # positions 转成 long，并保证和 cache 同设备。
        pos = positions.reshape(-1).to(device=cache.device, dtype=torch.long)
        selected = cache[pos]  # [T, D]

        half = head_size // 2
        # [T, 1, D/2]：中间的 1 是为了让 cos/sin 能广播到 heads 维
        cos = selected[:, :half].unsqueeze(1)
        sin = selected[:, half:].unsqueeze(1)

        # 与 HF 一致：cos/sin 在 fp32 建表，应用时转成 q/k 的 dtype。
        q_out = self._rotate(q, cos.to(q.dtype), sin.to(q.dtype))
        k_out = self._rotate(k, cos.to(k.dtype), sin.to(k.dtype))

        # 还原成调用方传入的形状
        return q_out.reshape(q_shape), k_out.reshape(k_shape)

    @staticmethod
    def _rotate(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """对最后一维做前后半维旋转。

        x:   [..., D]
        cos: [..., D/2]
        sin: [..., D/2]
        """
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        # 二维旋转矩阵：
        #   [x1']   [cos  -sin] [x1]
        #   [x2'] = [sin   cos] [x2]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict[str, Any] | None = None,
) -> RotaryEmbedding:
    """根据 rope_scaling 选择具体的 RoPE 实现。

    M1 只需要 Qwen3 的标准 RoPE（rope_scaling=None）。
    原仓库还支持 llama3 / yarn 缩放；这里留出位置，以后需要时再补。
    """
    if rope_scaling is None:
        return RotaryEmbedding(head_dim, rotary_dim, max_position, base)

    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
    if rope_type == "default":
        return RotaryEmbedding(head_dim, rotary_dim, max_position, base)

    raise NotImplementedError(f"M1 暂不支持 rope_type={rope_type!r}")


# 模型可能先用 meta device 初始化（此时张量没有真实存储）。
# RoPE 的 cos/sin 缓存必须在真实设备上建，所以用这个全局变量记住目标设备。
_ROPE_DEVICE: torch.device | None = None


def set_rope_device(device: torch.device) -> None:
    """在 create_model 之前调用，告诉 get_rope 把缓存建到哪个设备。"""
    global _ROPE_DEVICE
    _ROPE_DEVICE = device


@functools.cache
def get_rope(
    head_dim: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: tuple[tuple[str, Any], ...] | None = None,
) -> RotaryEmbedding:
    """构造并缓存 RotaryEmbedding。

    为什么 rope_scaling 是 tuple 而不是 dict：
    functools.cache 需要参数可哈希，dict 不可哈希。
    调用方如果有 dict，先写成 tuple(d.items())。

    注意：缓存只按参数区分，不区分设备。切换设备后应清缓存或重新启动。
    """
    rope_map = dict(rope_scaling) if rope_scaling is not None else None

    # 当前默认设备是 meta 时，torch.arange 建不出真实张量。
    default_device = torch.tensor([]).device
    if default_device.type == "meta":
        if _ROPE_DEVICE is None:
            raise RuntimeError("meta 设备下必须先调用 set_rope_device(device)")
        with torch.device(_ROPE_DEVICE):
            return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)

    with torch.device(default_device):
        return _get_rope(head_dim, rotary_dim, max_position, base, rope_map)


__all__ = ["RotaryEmbedding", "get_rope", "set_rope_device"]
