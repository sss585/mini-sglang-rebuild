# M9 Tensor Parallel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 完成 ROADMAP M9 理解级 TP；保留 tp=1 行为，明确多卡验证边界。

**Architecture:** 进程内 DistributedInfo 描述 TP rank/size；torch.distributed 实现集合通信。加载器在融合前切 HF 权重，模型使用 column/row/vocab parallel 层，Engine 分配本地 KV heads。已有服务仍是单 rank 启动，不将其伪装成多卡服务。

**Tech Stack:** Python / PyTorch / Gloo（CPU 测试）/ NCCL（CUDA 路径）。

**Spec:** ROADMAP.md M9；本轮对话批准的理解级范围。

## Global Constraints
- 保留用户尚未提交的注释；不复制参考仓库实现；详细中文注释。
- 不自动 commit/push，不扩展 M8 调度行为。
- 单 GPU 不声称已验证多 GPU；可以使用 CPU Gloo 多进程验证通信数学。
- tp=1 不要求建立进程组；tp>1 未初始化或配置不匹配时明确报错。

## Review Focus
- fused QKV / gate_up 必须先分别切片再融合，不能直接切整个融合矩阵。
- GQA：Q heads 可整除 TP；KV heads 可整除 TP 或 TP 为 KV heads 的整数倍并复制 KV。
- vocab 不能整除 TP 时补零并在 gather 后裁剪，不能采到 padding token。
- row parallel bias 只加一次；tied LM head 复用本地 embedding 权重。
- 不同 rank 的随机采样结果必须一致，模型/KV/配置必须使用同一 TP 布局。

### Task 1: 分布式信息与通信
Files: distributed/{__init__,info,impl}.py, utils/mp.py, tests/test_distributed.py
- [x] 写 DistributedInfo 验证、tp=1 identity、world_size=1 Gloo 集合通信测试，运行确认 RED。
- [x] 实现配置、上下文与显式进程组生命周期；all_reduce/all_gather/broadcast。
- [x] 运行测试确认 GREEN；不自动销毁外部进程组。

### Task 2: 并行层和权重分片
Files: layers/{linear,embedding,__init__}.py, models/weight.py, tests/test_tensor_parallel.py
- [x] 写分片重组测试（QKV、gate/up、row、vocab padding、GQA 复制、非法布局），确认 RED。
- [x] 实现 LinearColParallelMerged / LinearRowParallel / LinearQKVMerged / LinearOProj；vocab embedding reduce、LM head gather。
- [x] 权重在原始 HF 名字下切分后再融合；tp=1 路径不改变。
- [x] 验证所有原有 layer / weight 测试与新增测试。

### Task 3: 模型与 Engine 集成
Files: models/qwen3.py, engine/{config,engine}.py
- [x] 使用并行层与本地 head 数；本地 KV 显存预算；TP 配置校验与采样广播。
- [x] CPU Gloo 两 rank 小模型 prefill/decode 与单 rank logits/token 对齐；重复 KV 与 vocab padding 覆盖。
- [x] 真 Qwen3 GPU tp=1 回归，保持同步/overlap 正确。

### Task 4: 验收与学习笔记
Files: notes/M9.md, PROGRESS.md, ROADMAP.md
- [x] 跑完整测试、记录实际结果与不能验证的多 GPU 项。
- [x] 写阅读顺序、矩阵切分图、通信位置与四道口述题。
- [x] 只在验收通过后更新里程碑，不提交。

## 执行记录

- Task 1：`tests/test_distributed.py` RED→GREEN；真实 Gloo world_size=1/2 全部通过。
- Task 2：`tests/test_tensor_parallel.py` RED→GREEN；原 linear / embedding / weight 测试通过。
- Task 3：`tests/test_tp_engine.py` 先验证 HF/TP1，TP2 在缺失配置接口处 RED；接线后 GREEN。真实 Qwen3 tp1 logits diff=0、greedy 与 HF 相同。
- Ruling：保留 Engine 对普通 callable 的单 rank 接口；未声明 `_tp_info` 时视为复制模型 — M8 EchoModel 回归实际报错证明原接口需要保留 — 若误用复制模型为 TP>1，仍会因布局不符拒绝。
- Task 4：默认调度和强制同步各跑全部 30 个测试脚本，均通过；未提交、未推送。保留用户原有 scheduler/workers 注释与空白，`git diff --check` 仅报告原有 workers.py 空行尾部空格。
- Final review：独立审查完成，无 Critical；一个 Important：公开构造器绕过页数协商，已补复现测试并 RED→GREEN 修复；没有待办 Minor。
- Final: fixed 公开构造器页数未协调 — `tests/test_tp_engine.py` 直接构造器双 rank 回归 RED→GREEN；修复后默认调度与强制同步各 30/30，共 60/60 个脚本通过，完整命令退出码 0。
- Final: Ruling：NCCL、多 GPU CUDA stream 和性能不作通过声明 — 本机单 GPU，CPU Gloo 不能证明该路径 — 若当作生产多卡已验收则有通信/性能风险。
- Final: Ruling：Service 单 rank、单 WORLD（无 DP/PP/子组/优化通信/生产请求协调）维持范围 — 这是已批准的理解级目标 — 使用者必须自行实现多 rank 启动和一致请求输入，不能误作完整多卡服务。
- Final: Ruling：保留用户已有注释/空白与无关单 rank 行为 — 不做周边清理 — 原有 workers.py 尾部空格仍使全仓 diff --check 报一项；M9 修改路径检查通过。
- Final: Ruling：文档由主执行者补齐，不把审查时尚未完成的文档列为代码缺陷 — 已写 notes/M9.md 并更新里程碑 — 文档若夸大验证范围会误导，因此明确标注多 GPU 未验收。

