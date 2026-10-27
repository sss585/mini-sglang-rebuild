"""所有 LLM 模型的基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from minisgl.layers import BaseOP


class BaseLLMModel(ABC, BaseOP):
    """完整语言模型的基类。

    继承 ABC 后，@abstractmethod 才真正生效：
    子类必须实现 forward，否则不能实例化。
    """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...
