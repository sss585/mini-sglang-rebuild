"""算子的基类：自定义的参数命名与权重加载。

这个文件解决的问题
==================

HF 的 checkpoint 里，参数名是一串点分路径，例如：

    model.layers.0.self_attn.qkv_proj.weight
    model.layers.0.mlp.down_proj.weight
    model.embed_tokens.weight

我们的模型由一层层算子嵌套组成。BaseOP 让每个算子把自己的参数名
按"父前缀.自己的属性名"递归拼出来，正好对上 checkpoint 的名字。

名字是怎么拼出来的（以第 0 层为例）：

    Qwen3                 prefix=""
     └─ model             prefix="model"
         └─ layers        prefix="model.layers"
             └─ 0         prefix="model.layers.0"
                 └─ self_attn   prefix="model.layers.0.self_attn"
                     └─ qkv_proj prefix="model.layers.0.self_attn.qkv_proj"
                         └─ weight  →  model.layers.0.self_attn.qkv_proj.weight


为什么不用 torch.nn.Module
==========================

- 需要参数名精确对应 HF checkpoint 的点分名字；
- nn.Module 会自动给子模块加前缀、维护 buffer，和这里的加载方式冲突；
- 这里只做推理，不需要 autograd 的模块管理；
- 参数直接是普通 torch.Tensor，state_dict 的逻辑完全由我们自己控制。
"""

from __future__ import annotations
# ↑ PEP 563：类型注解延迟求值。
#   好处：可以写 dict[str, torch.Tensor]、_STATE_DICT | None 这些新语法，
#   也能在类里引用尚未定义的类型，不必加引号。

from abc import abstractmethod
# @abstractmethod 用来标记"子类应该实现"的方法。
# 注意：它只有配合 abc.ABC / ABCMeta 才会真正阻止实例化。
# 本文件的 BaseOP 没有继承 ABC，所以这里的 @abstractmethod 只是文档约定。

from typing import Any, Generic, TypeAlias, TypeVar
# Any       ：任意类型，用于 forward 的参数和返回值。
# Generic   ：让类支持泛型参数，例如 OPList[RMSNorm]。
# TypeAlias ：标记"这是一个类型别名"，只影响可读性和类型检查。
# TypeVar   ：声明类型变量，用于泛型。

import torch

# 类型别名：state_dict 的统一格式是 {参数名: 张量}。
# TypeAlias 只查器看的，运行时就是普通 dict。
_STATE_DICT: TypeAlias = dict[str, torch.Tensor]


def _join(prefix: str, name: str) -> str:
    """拼接点分名字。

    例子：
        _join("", "weight")                 -> "weight"
        _join("model", "embed_tokens")      -> "model.embed_tokens"
        _join("model.layers.0", "weight")   -> "model.layers.0.weight"
    """
    return f"{prefix}.{name}" if prefix else name


class BaseOP:
    """所有带参数算子的基类。

    参数约定：
    - 直接存成普通 torch.Tensor 属性，而不是 torch.nn.Parameter；
    - 下划线开头的属性被视为内部状态，不进入 state_dict；
    - 属性值是另一个 BaseOP 时，递归收集它的参数。

    @abstractmethod 的注意事项：
    BaseOP 没有继承 abc.ABC，所以 Python 不会阻止实例化缺少 forward 的子类。
    这里的标记只是告诉读者"子类需要实现 forward"。原仓库保持同样行为。
    """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...
    # *args / **kwargs       ：允许子类定义任意签名的 forward。
    # ...（Ellipsis）        ：函数体占位，表示"这里什么都不做"。
    # 因为方法体是 ...，子类必须提供真正的实现才能完成计算。

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """让算子可以像函数一样调用。

        op(x) 等价于 op.forward(x)，和 torch.nn.Module 的使用习惯一致。
        这样模型代码里可以写 `self.norm(x)`，读起来更自然。
        """
        return self.forward(*args, **kwargs)

    def state_dict(
        self,
        *,
        prefix: str = "",
        result: _STATE_DICT | None = None,
    ) -> _STATE_DICT:
        """递归收集参数，返回 {点分名字: 张量}。

        参数：
        - prefix：当前算子所处的前缀，顶层调用时为空字符串；
        - result：递归时共享的累加字典。

        为什么需要 result：
        递归时如果每个子算子都新建 dict，最后还要一层层合并，既慢又费内存。
        传同一个 result 进去，所有层直接往里写，最后返回的是一整份。

        为什么参数前面有单独的 `*`：
        这是"keyword-only"语法，调用时必须写 prefix=... / result=...，
        不能按位置传，避免和业务参数混淆。
        """
        result = {} if result is None else result

        # list(...) 先复制一份迭代对象。
        # 这样即使循环体里修改了 self.__dict__，也不会触发
        # "dictionary changed size during iteration" 错误。
        for name, value in list(self.__dict__.items()):
            if name.startswith("_"):
                continue  # _cache / _handle 之类的内部状态，不是权重

            if isinstance(value, torch.Tensor):
                # 普通参数：直接记录，例如 "model.embed_tokens.weight"
                result[_join(prefix, name)] = value

            elif isinstance(value, BaseOP):
                # 子算子：把当前名字作为它的前缀，继续往下递归。
                # 例如 self.layers 是 OPList，调用
                #   layers.state_dict(prefix="model.layers", result)
                value.state_dict(prefix=_join(prefix, name), result=result)
# 递归逐级前缀
        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        """按名字把张量装回属性。

        关键设计：从传入的 state_dict 里 pop 已消费的 key。
        - 这样顶层调用结束时，dict 里剩下的就是 checkpoint 中多余的 key；
        - 可以精确报错，而不是静默忽略拼写错误或多余参数。

        _internal 的作用：
        子算子递归加载时传 _internal=True，表示"不要在这里检查剩余 key"。
        否则每个子算子都会看到别人还没消费的 key，误报错误。
        最后由最外层（_internal=False）统一检查一次。
        """
        for name, value in list(self.__dict__.items()):
            if name.startswith("_"):
                continue

            if isinstance(value, torch.Tensor):
                key = _join(prefix, name)
                if key not in state_dict:
                    raise RuntimeError(f"Missing key in state_dict: {key}")

                tensor = state_dict.pop(key)  # pop：取走并从 dict 删除
#                ---检验，要求的和有的是否能对上                  

                # shape 必须完全一致，否则后面的矩阵乘会静默算错
                if value.shape != tensor.shape:
                    raise RuntimeError(
                        f"Shape mismatch for {key}: expected {tuple(value.shape)}, "
                        f"got {tuple(tensor.shape)}"
                    )

                # dtype 也必须一致：bf16 / fp32 混用会悄悄改变精度
                if value.dtype != tensor.dtype:
                    raise RuntimeError(
                        f"Dtype mismatch for {key}: expected {value.dtype}, got {tensor.dtype}"
                    )

                # setattr 替换属性：把占位张量换成 checkpoint 里的真实权重
                setattr(self, name, tensor)

            elif isinstance(value, BaseOP):
                # 子算子：带着 "父前缀.属性名" 继续递归
                value.load_state_dict(
                    state_dict,
                    prefix=_join(prefix, name),
                    _internal=True,
                )

        # 只有最外层检查剩余 key；子层的剩余 key 留给外层统一处理
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")


class StateLessOP(BaseOP):
    """没有参数的算子。

    典型例子：RoPE 的旋转计算只需要 cos/sin，不需要可学习权重。
    它继承 BaseOP 是为了获得 __call__ 和统一接口，
    但 state_dict 恒为空，load_state_dict 只检查有没有多余的 key。
    """

    def state_dict(
        self,
        *,
        prefix: str = "",
        result: _STATE_DICT | None = None,
    ) -> _STATE_DICT:
        # 无参数算子没有任何 key 要记录。
        # prefix 用不到，但仍保留在签名里，保证和 BaseOP 的接口一致；
        # del 是告诉读者（和类型检查器）"这个参数故意不使用"。
        del prefix
        return result if result is not None else {}

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        del prefix  # 同上：接口一致，但这里没有参数需要匹配
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")


# TypeVar 声明一个类型变量 T，bound=BaseOP 表示：
# T 只能是 BaseOP 或它的子类。这样 OPList[RMSNorm] 的类型检查才有意义。
T = TypeVar("T", bound=BaseOP)


class OPList(BaseOP, Generic[T]):
    """按下标管理一组同类算子。

    例如 Qwen3 的 28 个 decoder layer：参数名是 layers.0.*、layers.1.* ...
    为什么不用普通 list：普通 list 没有 state_dict / load_state_dict，
    模型递归收集参数时会直接跳过它。OPList 让"一组算子"也成为一个算子。

    Generic[T] 只是类型标注，运行时不会检查元素类型。
    """
# 把同一阶段的不同层打包在一起，作为一个算子类型
    def __init__(self, ops: list[T]) -> None:
        # 注意属性名是 op_list：它本身不是 Tensor 也不是 BaseOP，
        # 所以必须重写 state_dict / load_state_dict，不能依赖 BaseOP 的通用逻辑。
        self.op_list = ops

    def state_dict(
        self,
        *,
        prefix: str = "",
        result: _STATE_DICT | None = None,
    ) -> _STATE_DICT:
        result = {} if result is None else result
        for i, op in enumerate(self.op_list):
            # 下标转成字符串，例如 prefix="layers"、i=3
            #   -> 子前缀 "layers.3"
            op.state_dict(prefix=_join(prefix, str(i)), result=result)
        return result

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for i, op in enumerate(self.op_list):
            op.load_state_dict(
                state_dict,
                prefix=_join(prefix, str(i)),
                _internal=True,  # 由最外层 OPList 统一检查剩余 key
            )

        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict.keys())}")
