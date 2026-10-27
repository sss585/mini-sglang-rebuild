"""mini-sglang rebuild.

原仓库没有这个文件（它是 namespace package）。这里刻意保留 `__init__.py`：
让本目录成为普通包，避免 Python 把本目录与原仓库的同名目录合并成一个
namespace 包——否则你还没写的模块会悄悄从原仓库加载，学习时很难发现。
"""
