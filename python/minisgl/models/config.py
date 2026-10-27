"""模型配置：把 HuggingFace 的 PretrainedConfig 转成本仓库使用的 ModelConfig。

为什么需要这一层：

- HF 的 config 字段名、默认值、嵌套结构（如 text_config / rope_scaling）各模型不同；
- 本仓库的模型与层代码只依赖一套稳定的字段（见 ModelConfig）；
- 只在这里做一次"翻译"，后面就不用到处 getattr。
"""

from __future__ import annotations
# ↑ PEP 563：让类型注解延迟求值。
#   好处 1：可以写 list[str]、dict[str, Any] 这类新语法（Python 3.9+）；
#   好处 2：类里可以引用尚未定义的类型（前向引用），不必加引号。
#   对本文件来说主要是统一风格；Python 3.12 本身已经支持这些语法。

from dataclasses import dataclass
from typing import Any

from transformers import PretrainedConfig
# PretrainedConfig 是所有 HF config 的基类（Qwen3Config 继承它）。
# 这里只用于类型标注，运行时并不依赖某个具体子类——只要对象有那些属性即可。


@dataclass(frozen=True)#自动生成init等样版方法，且frozen冻结配置，精致修改
class RotaryConfig:
    """RoPE（旋转位置编码）的参数。

    @dataclass 会自动生成 __init__ / __repr__ / __eq__，省掉样板代码。
    frozen=True 表示实例创建后不可修改：
    - 配置在模型生命周期内不应变化，冻结能防止某处代码偷偷改掉它；
    - 冻结的对象可哈希，能放进 set / 当 dict 的 key。
    注意：frozen 只阻止"换掉属性"，不阻止修改属性内部的可变对象（比如 dict）。
    """

    head_dim: int       # 每个 attention head 的维度；Qwen3-0.6B = 128
    rotary_dim: int     # 实际做旋转的维度；Qwen3 是全维度旋转，等于 head_dim
    max_position: int   # 最大位置数；Qwen3-0.6B = 40960
    base: float         # RoPE 基数 theta；Qwen3-0.6B = 1e6（越大越利于长文本外推）
    scaling: dict[str, Any] | None  # 长上下文缩放配置；Qwen3-0.6B 为 None（不缩放）


@dataclass(frozen=True)
class ModelConfig:
    """模型结构参数，与具体权重无关。

    这些字段的名字与原仓库保持一致，方便直接 diff。
    """

    num_layers: int             # decoder  隐藏层 层数；Qwen3-0.6B = 28  每一层都归一化+自注意力
    num_qo_heads: int           # Q head 数；Qwen3-0.6B = 16
    num_kv_heads: int           # KV head 数（GQA）；Qwen3-0.6B = 8
    head_dim: int               # 每个 head 的维度；Qwen3-0.6B = 128
    hidden_size: int            # 隐藏层维度；Qwen3-0.6B = 1024
    vocab_size: int             # 词表大小；Qwen3-0.6B = 151936
    intermediate_size: int      # FFN 中间层维度；Qwen3-0.6B = 3072
    rms_norm_eps: float         # RMSNorm 里防止除零的 epsilon；Qwen3-0.6B = 1e-6
    rotary_config: RotaryConfig # 嵌套的 RoPE 参数
    hidden_act: str             # FFN 激活函数；Qwen3-0.6B = "silu" silu(x) = x · σ(x) = x / (1 + e^(-x))
    tie_word_embeddings: bool   # 输入 embedding 与 lm_head 是否共享权重；Qwen3-0.6B = True

    # 以下字段 M1（dense Qwen3）用不到，但接口先保留，M10 的 MoE 会用到。
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool

    model_type: str             # 例如 "qwen3"、"llama"；用来决定用哪个模型类 dense/moe
    architectures: list[str]    # HF 给出的类名，例如 ["Qwen3ForCausalLM"]

    @property
    def is_moe(self) -> bool:
        """是否 MoE 模型。

        @property 让 is_moe 像属性一样访问（cfg.is_moe），不用加括号调用。
        它是由 model_type 推导出来的"计算属性"，不单独存字段，
        避免存两份数据后不一致。
        """
        return "moe" in self.model_type

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> "ModelConfig":
        """从 HF 的 config 对象构造 ModelConfig。

        @classmethod 的第一个参数是类本身（cls），不是实例：
        - 调用方式：ModelConfig.from_hf(hf_config)，不需要先创建 ModelConfig；
        - 用 cls(...) 而不是写死 ModelConfig(...)，子类调用时能拿到子类。

        返回类型写成字符串 "ModelConfig"，配合 from __future__ import annotations
        也可以不加引号；这里保留引号是为了直观。
        """
        # getattr(obj, "name", default)：等价于 obj.name，但字段不存在时返回 default，
        # 不会抛 AttributeError。HF 各家 config 的字段并不完全统一，靠它做兼容。

        # head_dim：Qwen3 的 config.json 直接给出 128；
        # 有些模型不给，就用 hidden_size / num_attention_heads 推导。
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = config.hidden_size // config.num_attention_heads

        # GQA：KV head 数通常小于 Q head 数（Qwen3 是 8 vs 16）；
        # 字段缺失时退化成 MHA（每个 Q head 都有独立 KV）。
        num_kv_heads = getattr(config, "num_key_value_heads", None)
        if num_kv_heads is None:
            num_kv_heads = config.num_attention_heads

        return cls(
            num_layers=config.num_hidden_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            rms_norm_eps=config.rms_norm_eps,
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,  # Qwen3 全维度旋转
                max_position=config.max_position_embeddings,
                base=config.rope_theta,  # Qwen3 直接给；Mistral 等可能放在 rope_scaling 里
                scaling=getattr(config, "rope_scaling", None),
            ),
            hidden_act=config.hidden_act,
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            # dense 模型这些值都是 0 / False；用 getattr 兼容未来的 MoE 模型。
            # num_local_experts 是 HF 对某些 MoE 模型的叫法，num_experts 是另一种叫法。
            num_experts=getattr(config, "num_local_experts", getattr(config, "num_experts", 0)),
            num_experts_per_tok=getattr(config, "num_experts_per_tok", 0),
            moe_intermediate_size=getattr(config, "moe_intermediate_size", 0),
            norm_topk_prob=getattr(config, "norm_topk_prob", False),
            model_type=config.model_type,
            architectures=getattr(config, "architectures", []),
        )
