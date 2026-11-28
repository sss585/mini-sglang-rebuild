# 进度

## 总览

### 主路径：计算与集成

| 级别 | 主题 | 状态 | 完成日期 | 验收结果 |
|---|---|---|---|---|
| M0 | 参照系与环境 | 已完成 | 2026-10-26 | 见下 |
| M1 | 单序列 Transformer | 已完成 | 2026-10-27 | logits 逐位一致；greedy 8 tokens 一致 |
| M2 | KV cache + 分页 attention | 已完成 | 2026-10-28 | logits 逐位一致；page_size 1/16 输出一致 |
| M3 | 批处理 + prefill/decode + 采样 | 已完成 | 2026-10-30 | batch == 逐条；greedy 与 M2 一致；采样可复现 |
| M4 | 调度器 + chunked prefill | 已完成 | 2026-11-02 | chunked == 整段；短请求不被饿死；decode_first 生效 |
| M5 | Radix cache | 已完成 | 2026-11-03 | 前缀命中 cached_len>0；输出一致；淘汰不崩溃 |
| M6 | Engine 完整化 + CUDA graph | 部分完成 | 2026-11-07 | Engine.from_config/页数预算/GraphRunner 完成；torch_ref 不支持图捕获 |
| M7 | 多进程服务 | 已完成 | 2026-11-12 | 多进程 Service；SSE / shell；进程拓扑一致 |
| M8 | Overlap scheduling | 已完成 | 2026-11-20 | 同步/overlap 两套 27 个测试通过；最终 decode 复测约 1.02× / 1.07× |
| M9 | Tensor Parallel（理解级） | 已完成 | 2026-11-27 | TP=1 单卡回归；CPU Gloo 两 rank 数学对齐；NCCL 多 GPU 未实测 |
| M10 | Kernel / MoE（选做） | 未开始 | | |

### 可选支线：控制面（纯 Python，暂停）

| 级别 | 主题 | 状态 | 完成日期 | 验收结果 |
|---|---|---|---|---|
| C0 | 单请求生成循环 | 暂停 | | |
| C1 | 多请求队列 | 未开始 | | |
| C2 | 静态批处理 | 未开始 | | |
| C3 | 连续批处理 | 未开始 | | |
| C4 | prefill / decode + budget | 未开始 | | |
| C5 | chunked prefill | 未开始 | | |
| C6 | 分页 KV 分配器 | 未开始 | | |
| C7 | Radix cache（纯 Python） | 未开始 | | |
| C8 | 接口收口 | 未开始 | | |

## M0 检查清单

前六项已由 Claude 在 2026-10-26 跑通，2026-10-27 用离线模式复跑通过（见下），重点看日志里的数据流。

- [x] `scripts/run_rebuild.sh scripts/env_check.py` 通过，且 `minisgl` 指向本仓库
- [x] 原仓库 greedy 跑通，记录首次耗时
- [x] 原仓库连跑两次，token 完全一致
- [x] HF greedy 跑通
- [x] `compare_tokens.py` 对比结果记录在下面
- [x] `oracle/hf_logits.py` 生成 M1 的 logits 参照
- [x] `notes/M0.md` 写完，三张口述题能答

## 记录

### M0（2026-10-26 基线）

- 环境快照：Python 3.12.14，torch 2.8.0+cu129，transformers 4.57.3，flashinfer 0.7.0.post1，GPU RTX 4060 Laptop 8GB（sm_89），初始 free 6.9GiB
- 原仓库首次运行：init 7.78s + generate 12.59s（含 flashinfer JIT）
- 原仓库第二次运行：init 5.72s + generate 0.85s（JIT 缓存命中）
- 原仓库两次运行：token 完全一致
- HF vs 原仓库（prompt = "The capital of France is"，greedy，8 tokens）：
  - input_ids：MATCH（5 tokens）
  - output_ids：MATCH（8 tokens）
  - 输出文本：`" Paris. The capital of France is also"`
- 显存（`--memory-ratio 0.5 --cuda-graph-max-bs 0`）：KV cache 21133 tokens / 2.26GiB，初始化后剩余 3.33GiB
- 本机限制：`sgl_kernel` 只有 sm100 构建，在 sm_89 上 import 失败；`fa` 后端和 fused MoE 不可用，`auto` 选 `fi`，实测可用
- 遇到的问题：无
- 2026-10-27 复跑（离线模式，`--model` 指本地 snapshot）：原仓库 init 4.40s + generate 1.41s，第二次 2.50s + 0.79s；两次 token 一致；HF vs 原仓库 input/output 全 MATCH

### M1（2026-10-27）

- 实现：config → weight → base → norm → rotary → embedding → activation → linear → qwen3
- 验收：`scripts/run_rebuild.sh tests/test_qwen3.py`
  - 最后一个位置 logits（bf16）：`max |diff| = 0.0000`，argmax 一致
  - greedy 8 tokens：`[12095, 13, 576, 6722, 315, 9625, 374, 1083]`，与 HF 完全一致
  - 输出文本：`" Paris. The capital of France is also"`
- 全部测试：base / config / weight / norm / rotary / embedding / activation / linear / qwen3 均 ALL PASS
- 已知简化：无 KV cache、无 batching/Context、无 fused residual norm；M2/M3/M6 收敛
- 遇到的问题：RoPE 的 `[T,H,D]` 形状识别错误（已修复）；tied lm_head 需 pop checkpoint 的 `lm_head.weight`

### M2（2026-10-28）

- 实现：kvcache/base → mha_pool → attention/base → torch_ref → layers/attention → core(Context/Req/Batch) → models/runner → qwen3 接入 KV cache
- 验收：`scripts/run_rebuild.sh tests/test_attention.py`、`tests/test_qwen3.py`
  - 最后一个位置 logits（bf16）：`max |diff| = 0.0000`
  - prefill + 8 次 decode 的 greedy tokens 与 HF 完全一致
  - `page_size=1` 与 `page_size=16` 输出完全一致
  - 显存手算：112 KiB/token × 21133 tokens ≈ 2.26 GiB，与 M0 原仓库日志一致
- 全部测试：base / config / weight / norm / rotary / embedding / activation / linear / core / kvcache / attention / qwen3 均 ALL PASS
- 已知简化：torch_ref attention（非 FlashInfer）、SimpleRunner（非 Scheduler）、无 chunked prefill / 前缀复用 / TP
- 遇到的问题：完整 prefill 用显式 mask 时，单层差 0.0005，28 层累积到 0.28；改为完整 prefill 用 `is_causal=True`、decode 不遮、chunked prefill 才用显式 mask 后恢复 0.0

### M3（2026-10-30）

- 实现：core(SamplingParams/Req/Batch) → engine/sample → engine/engine → scheduler/table/utils/prefill/decode/scheduler
- 验收：`scripts/run_rebuild.sh tests/test_sample.py`、`tests/test_scheduler.py`
  - 三条长度不同（5/7/3）的请求一次 batch forward，结果与逐条 forward 完全一致
  - greedy 8 tokens 与 M2/HF 完全一致；`page_size=1` 与 16 一致
  - `max_tokens` 生效；EOS 提前结束正确
  - `temperature=0.8, top_k=50, top_p=0.9` 同一 seed 两次运行结果一致
- 全部测试：activation / attention / base / config / core / embedding / kvcache / linear / norm / qwen3 / rotary / sample / scheduler / weight 均 ALL PASS
- 已知简化：纯 PyTorch 采样、静态 page_table 行分配、无 chunked prefill / 前缀复用 / CUDA graph / 重叠调度
- 遇到的问题：`is_greedy` 在 temperature=0 时与 top_k 无关（测试断言写错）；float32 下 `1e-6` 不能直接 `==`；EOS 结束时 `can_decode` 可能仍为真，必须显式移出 running

### M4（2026-11-02）

- 实现：scheduler/config → prefill(ChunkedReq/PrefillAdder) → scheduler 配置化与 chunk 处理 → torch_ref 的 chunked attention
- 验收：`scripts/run_rebuild.sh tests/test_prefill.py`、`tests/test_scheduler.py`
  - 10-token prompt 按预算 4 切成 4/4/2；前两块不采样，最后一块才出 token
  - chunked prefill 与整段 prefill 输出完全一致，也与 HF greedy 一致
  - 20-token 长请求分 5 块，短请求第 5 步开始，不被无限拖后
  - `decode_first=True` 时 decode 先于 prefill
- 全部测试：activation / attention / base / config / core / embedding / kvcache / linear / norm / prefill / qwen3 / rotary / sample / scheduler / weight 均 ALL PASS
- 已知简化：chunked attention 用“左补零 q + is_causal”保证数值一致（M6 换 FlashInfer）；无 CacheManager 预留、无混合 prefill+decode batch、无前缀复用
- 遇到的问题：显式 bool mask 与 is_causal 触发不同 SDPA kernel，单层差 1e-5，28 层累积到 0.2656，第 6 个 token 分叉；改为补零 + is_causal 后 logits diff 恢复 0.0

### M5（2026-11-03）

- 实现：kvcache/radix_cache → kvcache/naive_cache → scheduler/cache → prefill 匹配/加锁 → scheduler 每步分配页与 cache_req → Engine 动态 page_table
- 验收：`scripts/run_rebuild.sh tests/test_radix_cache.py`、`tests/test_cache_manager.py`、`tests/test_prefix_cache.py`
  - 相同 prompt 的第二个请求命中 4 个 token，输出与单独运行一致
  - 共享 5 token 前缀、不同后缀的请求命中；`page_size=16` 按页命中 16 个 token
  - 容量不足触发淘汰，A 的前缀被清空，B 输出仍正确；radix 与 naive 输出一致
- 全部测试：activation / attention / base / cache_manager / config / core / embedding / kvcache / linear / norm / prefill / prefix_cache / qwen3 / radix_cache / rotary / sample / scheduler / weight 均 ALL PASS
- 已知简化：纯 PyTorch 前缀比较；无 token_pool、lazy free、abort、host cache；chunked 中间块只分配页、不插缓存
- 遇到的问题：最后一个 prompt token 不能参与匹配（否则 extend_len=0）；页对齐（插入/匹配/回收都要按页）；尾部页和重复页必须分别释放；Engine 的 page_table 列数必须按页对齐

### M6（2026-11-07，部分完成）

- 实现：engine/config（EngineConfig）→ engine/engine（from_config、meta 初始化、权重加载、显存预算、dummy req/page、graph 分支）→ engine/graph（GraphCaptureBuffer/GraphRunner）→ attention/base（supports_cuda_graph）
- 验收：`scripts/run_rebuild.sh tests/test_engine.py`、`tests/test_graph.py`
  - num_pages 手算 = 28086，与 `_estimate_num_pages` 一致
  - `Engine.from_config` 加载 Qwen3-0.6B，greedy 8 token 与 HF 一致
  - dummy 行指向 dummy 页最后一个槽位
  - torch_ref 后端下 GraphRunner 自动关闭，`pad_batch` 不改变真实请求
- 全部测试：20 个文件 ALL PASS
- 未完成：真实 CUDA graph 捕获。torch_ref 是 Python 循环 + 动态 shape + 变长 KV，无法在 replay 时用固定 kernel 参数表达；需要先接 FlashInfer（M10），把 `supports_cuda_graph` 设为 True 并实现三个 capture 接口。
- 已知简化：无 TP/分布式、无 MoE、无 token_pool；`cuda_graph_max_bs=0` 与默认值输出一致（两者当前都关闭图）

### M7（2026-11-12）

- 实现：message（backend/tokenizer/frontend + 序列化）→ tokenizer/detokenize → utils/mp（ZMQ + msgpack）→ server/workers/service/api_server/launch → llm/llm（进程内）
- 验收：`tests/test_message.py`、`tests/test_tokenizer.py`、`tests/test_llm.py`、`tests/test_service.py`、`tests/test_api.py`
  - 进程内 LLM 输出 token/文本与 HF 一致
  - 多进程 Service 非流式与流式输出一致
  - OpenAI 兼容接口 `stream=false` 与 `stream=true` 一致
  - shell 模式逐 token 输出
- 全部测试：25 个文件 ALL PASS
- 进程拓扑：frontend(Service) → tokenizer → scheduler → detokenizer → frontend
- 已知简化：单 rank（无 TP/广播）、Abort 未真正取消、tokenizer 只有 1 个、请求用锁串行化、无 overlap scheduling
- 遇到的问题：spawn 子进程需顶层函数；ZMQ bind/connect 顺序用 ack_queue 协调；tensor 序列化要 CPU + bytes；流式 UTF-8 用末尾 “�” hold；EOS 不进入输出

### M8（2026-11-20 验收）

- 实现：Engine 专用计算 stream、异步 D2H + event → TableManager.token_pool → Scheduler 提交/结果处理拆分、normal_loop / overlap_loop → 服务 worker 接入。
- 接口：`run_step()` 保留同步单步语义；`run()` 和 scheduler worker 按环境变量选择主循环。`MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 为同步基线。
- 验收：默认 CUDA overlap 与强制同步模式各跑全套 27 个测试文件，均 ALL PASS；新增 `tests/test_overlap.py` 覆盖 EOS、chunk、页边界、重复请求和流水线排空；`tests/test_async_engine.py` 覆盖调用方立即释放 Batch 的跨 stream 生命周期。
- 真实 decode 基准：5-token prompt，生成 24 token，仅计后 23 步 decode，交替各测 5 次取中位数，torch_ref / graph 关闭。
  - 最终复测 bs=1：同步 744.40 ms / 30.90 token/s；overlap 729.20 ms / 31.54 token/s，1.021×。
  - 最终复测 bs=4：同步 935.12 ms / 98.38 token/s；overlap 874.58 ms / 105.19 token/s，1.069×。
  - 前次样本为 1.296× / 1.036×；噪声明显，不承诺稳定加速。所有轮次 greedy token MATCH；复现脚本 `scripts/benchmark_overlap.py`。
- 页/行回收：EOS 后最多多算一步，丢弃额外 token，用 in-flight 计数延迟资源释放；额外检查 6 条不同生成长度的请求复用 2 个并发槽位，缓存自检通过。
- 踩坑：临时 `out_slots` 跨 stream 使用但未声明生命周期，allocator 提前复用显存导致越界/token 分叉；`record_stream` 与事件分别保证生命周期和执行顺序。
- 已知取舍：overlap 暂缓运行中请求的新前缀入树，结束排空后再插入；CUDA graph 仍未启用；HTTP 前端串行化未改；不承诺不同调度模式下随机采样逐 token 一致。细节和浏览顺序见 `notes/M8.md`。

### M9（2026-11-27，理解级）

- 实现：distributed/info + impl（布局、SUM/MIN、gather、broadcast）→ utils/mp（显式进程组生命周期）→ 并行 linear / embedding → 原始 HF 权重先分片再融合 → Qwen3 本地 heads → Engine 本地 KV、全组页数 MIN、rank0 采样广播。
- 新增 `tests/test_distributed.py`、`tests/test_tensor_parallel.py`、`tests/test_tp_engine.py`：无进程组 tp=1；Gloo world_size=1/2；QKV/gate_up/row 权重重组；GQA KV 复制；vocab=7 补齐裁剪；row bias；tied/untied。
- tiny Qwen3 fp32：两层、Q=4、KV=1/2、TP=2，与 HF / TP=1 的 prefill、逐步 decode logits 对齐；故意设置不同 rank RNG 种子后，采样 token 仍与 rank0 / TP=1 一致。
- 完整回归：独立审查修复后，默认调度与 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 重新各跑 30 个 `tests/test_*.py` 脚本，共 60/60 ALL PASS，完整命令退出码 0；`test_overlap.py` 内部仍显式覆盖两种循环。
- 真实 Qwen3-0.6B 单 GPU tp=1：bf16 logits `max |diff| = 0.0000`；8 个 greedy token 为 `[12095, 13, 576, 6722, 315, 9625, 374, 1083]`，与 HF 一致；page_size=1/16 一致。M7 Service / API 与 M8 异步生命周期测试继续通过。
- 回归发现并修复：Engine 新增布局校验最初要求所有 callable 都有 `_tp_info`，破坏 M8 EchoModel 测试；普通 callable 按单 rank 复制模型处理，分片模型仍检查布局。
- 独立审查发现并修复：公开 `Engine(...)` 也能接收分片模型，但最初只有工厂协调页数，可能导致 rank 间容量不同、请求准入分歧与集合通信挂起；补直接构造器双 rank 回归，亲见 RED→GREEN，所有入口均协调页数。
- 验证边界：只有 CPU Gloo 真双进程，没有双 GPU 硬件，因此不声称 NCCL、多 GPU overlap 或 TP 性能已验证。Service 仍为单 rank 启动；调用方需自行启动 rank 并协调相同请求/批次；自动 KV 显存预算依赖 CUDA。
- 学习笔记：`notes/M9.md`，含阅读顺序、切分轴图、通信位置、GQA 复制示例和四道口述题。M6 真实 CUDA graph 遗留不变；未开始 M10。
