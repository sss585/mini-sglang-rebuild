"""采样：把 logits 变成下一个 token（M3）。

一次 forward 会得到一个 batch 的 logits：

    logits: [bs, vocab]

每条请求的 `SamplingParams` 可以不同，所以采样要"按行"做：

    temperatures[i] / top_k[i] / top_p[i] 作用于 logits[i]

采样流水线
==========

    logits
      │ 1. greedy 快路径：所有请求都是 greedy -> argmax，直接返回
      │ 2. temperature：logits / T
      │ 3. softmax -> probs
      │ 4. top-k：只保留概率最大的 k 个候选
      │ 5. top-p：只保留累计概率达到 p 的最小候选集合
      │ 6. 重新归一化
      │ 7. multinomial：按概率抽一个 token
      ▼
    next_tokens [bs]

顺序很重要：temperature 必须在 softmax 之前；top-k / top-p 都在
概率空间里做，先 top-k 再 top-p（先砍掉明显不可能的，再按累计概率截断）。

M3 用纯 PyTorch 实现，正确优先；M6/M10 可以换成 FlashInfer 的融合 kernel。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch

if TYPE_CHECKING:
    from minisgl.core import Batch


@dataclass
class BatchSamplingArgs:
    """一个 batch 的采样参数（已经搬到 device 上）。

    - temperatures 为 None：整个 batch 都是 greedy，直接 argmax；
    - top_k / top_p 为 None：表示所有请求都不限制这一项。

    用 None 而不是"填一堆默认值"，是为了让快路径不必创建张量。
    参数结构体类型
    """

    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None


def make_device_tensor(
    data: List,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """把 Python 列表变成一个 device 上的张量。"""
    return torch.tensor(data, dtype=dtype, device=device)


def sample_impl(#具体执行函数
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
) -> torch.Tensor:
    """按行采样，返回 [bs] 的 token id。"""
    # 1. temperature：在 logits 空间缩放。
    #    T < 1 让分布更尖（更接近 argmax），T > 1 让分布更平。
    #    temperatures 已经是 [bs, 1] 形状，按行广播。
    scaled = logits / temperatures.unsqueeze(-1)

    # 2. softmax 得到概率。用 float32 计算，避免 bf16 下的精度问题。
    probs = torch.softmax(scaled, dim=-1)

    # 3. top-k：每行只保留概率最大的 k 个。
    #    k 可能逐行不同（例如一条请求 top_k=10、另一条 top_k=50），
    #    但 torch.topk 要求所有行用同一个 k，
    #    所以先按“最大的 k”统一取一次，再按每行自己的阈值过滤。
    if top_k is not None:
        # top_k: [bs]（int32）。
        # .long()：转成 int64，gather / topk 的索引习惯用 int64。
        # .clamp(max=probs.size(-1))：k 不能超过这一行的候选数（vocab），
        # 否则 torch.topk 会报错。
        k = top_k.long().clamp(max=probs.size(-1))
        #vocab词表---转成int64，然后clamp比较，k<输入的vocab维度(-1维)
        #k=[bs]不变
        # k.max()：取所有行里最大的 k，返回 0 维张量。
        # .item()：把 0 维张量取成一个 Python 数字（会触发一次 GPU->CPU 同步）。
        # int(...)：torch.topk 的 k 参数必须是 Python int，不能是张量。
        k_max = int(k.max().item())

        # probs.topk(k_max, dim=-1) 返回一个 namedtuple：
        #   values:  [bs, k_max]，每行概率从大到小排序
        #   indices: [bs, k_max]，对应的 token id（这里只需要概率，用不到）
        # .values 取出概率那部分。
        top_values = probs.topk(k_max, dim=-1).values#只能共用一个k，先按大的取

        # 每行“第 k 大”的概率就是这一行的阈值。
        #   k - 1            : [bs]，转成 0 基下标（第 k 大 -> 下标 k-1）
        #   .unsqueeze(-1)   : [bs, 1]，因为 gather 的 index 必须和输入维数相同---和top_v对齐
        #   .gather(-1, idx) : 沿最后一维按 idx 取值；
        #                      输出形状 = index 形状 = [bs, 1]
        # 所以 kth[i, 0] = top_values[i, k[i] - 1]。
        kth = top_values.gather(-1, (k - 1).unsqueeze(-1))#gather---聚合---只留下后面坐标中的---k-1
        # 得到各个k-1处的值---下限---“每行按住行号不动，按 idx 给每行挑一个列号”。---（-1维度）即使实际logit维度
        # index要求与实际同维，按维度中的序号保留

        # probs < kth：kth 是 [bs, 1]，会广播成 [bs, vocab] 的 bool 掩码。
        # masked_fill 把 True 的位置置 0，也就是丢掉第 k 名之后的候选。
        # 用 < 而不是 <=：概率等于阈值的 token 会保留；
        # 如果存在并列，可能留下超过 k 个，但不影响正确性。
        probs = probs.masked_fill(probs < kth, 0.0)#去除<k的

    # 4. top-p（nucleus）：按概率从大到小累加，
    #    只保留"累计概率还没超过 p"的那些 token。
    if top_p is not None:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)#按累加概率求
        # 当前 token 之前的累计概率 >= p，说明它已经落在核外。
        remove = cumulative - sorted_probs >= top_p.unsqueeze(-1)
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)#对sort的标记去除
        # scatter 回原来的 token 顺序。
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
        #建一张等大的表全0，然后把处理后的写回原位置

    # 5. 过滤后重新归一化，保证每行概率和为 1。
    probs = probs / probs.sum(dim=-1, keepdim=True)

    # 6. 按概率抽 1 个 token。
    #    torch.multinomial 使用全局 RNG；测试里用 torch.manual_seed 保证可复现。
    return torch.multinomial(probs, num_samples=1).squeeze(-1)#长度为1时删去维度/加上长度为1维度
    # 和下游对应，[[3*1]]改成 [3]
# multinomial多项分布---按概率抽签抽1个出来，

@dataclass
class Sampler:
    """把 `BatchSamplingArgs` 和 logits 组合成下一个 token。"""

    device: torch.device
    vocab_size: int

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        """在 forward 之前，把每条请求的参数整理成 device 张量。
        将相关参数整理成BatchSamplingArgs，forward之前"""
        params = [req.sampling_params for req in batch.reqs]

        # 快路径：全部 greedy。
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        MIN_T = 1e-6
        MIN_P = 1e-6

        # greedy 行用极小温度，效果等价于 argmax；
        # 这样混合 batch 也能走同一条采样路径。
        temperatures = [
            max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params
        ]
        # top_k = -1 表示不限制，用 vocab_size 表示"全都要"。
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]

        temperature_tensor = make_device_tensor(
            temperatures, torch.float32, self.device
        )

        top_k_tensor = None
        if any(k != self.vocab_size for k in top_ks):
            top_k_tensor = make_device_tensor(top_ks, torch.int32, self.device)

        top_p_tensor = None
        if any(p < 1.0 for p in top_ps):
            top_p_tensor = make_device_tensor(top_ps, torch.float32, self.device)
        # 以整批为单位

        return BatchSamplingArgs(
            temperatures=temperature_tensor,
            top_k=top_k_tensor,
            top_p=top_p_tensor,
        )#没构建就是不存在，跳过

    def sample(
        self,
        logits: torch.Tensor,
        args: BatchSamplingArgs,
    ) -> torch.Tensor:
        """logits [bs, vocab] -> next_tokens [bs]。
            传入logit，采样输出token的入口，forward之后
        """
        if args.temperatures is None:
            # greedy：每行取最大 logit 的下标。
            return torch.argmax(logits, dim=-1)

        # 采样路径统一用 float32 计算。
        return sample_impl(
            logits.float(),
            args.temperatures,
            args.top_k,
            args.top_p,
        )


__all__ = ["BatchSamplingArgs", "Sampler", "sample_impl", "make_device_tensor"]
