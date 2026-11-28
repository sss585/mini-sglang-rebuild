# mini-sglang 重写路线图

> 目标：不借助原仓库代码，从零写出一个行为一致的 mini-sglang；完成后能讲清每个流程为什么这样设计。
>
> - 原仓库（只读参考答案）：`/home/sxs/all_code/python/mini-sglang`
> - 本仓库（自己写）：`/home/sxs/all_code/python/mini-sglang-rebuild`

## 0. 目标与非目标

**目标**

- 单卡（RTX 4060 Laptop 8GB）跑通 Qwen3-0.6B 的完整服务链路。
- 目录、模块名、类名、函数签名与原仓库一一对应，能直接 diff。
- 每个机制都有可执行的验收，不靠“看起来对了”。

**非目标**

- 不在本机做多 GPU TP 实验：代码要写、`tp=1` 要跑通；`tp>1` 用 CPU Gloo 验证通信与数学，不代替多 GPU 验收。
- 不从零实现 FlashAttention / FlashInfer：先写 PyTorch 参考实现，再换库。
- 不追求与原仓库逐字节相同的性能：先正确，再优化。

## 1. 环境

| 项 | 值 |
|---|---|
| Python | `/home/sxs/miniconda3/envs/mini-infer/bin/python`（3.12，torch 2.8.0+cu129） |
| 原仓库 | `/home/sxs/all_code/python/mini-sglang`（editable 安装） |
| 模型 | `Qwen/Qwen3-0.6B`，缓存于 `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B` |
| GPU | RTX 4060 Laptop 8GB，sm_89 |
| 模型关键参数 | hidden=1024, 28 层, 16 Q heads / 8 KV heads, head_dim=128, intermediate=3072, vocab=151936, tie_word_embeddings=True, q/k norm |

两个包装脚本：

```bash
# 跑原仓库（参考答案）
scripts/run_ref.sh oracle/original_generate.py --prompt "The capital of France is" --max-new-tokens 8

# 跑本仓库（自己写的）
scripts/run_rebuild.sh scripts/env_check.py
```

`scripts/run_rebuild.sh` 会把本仓库的 `python/` 放到 `PYTHONPATH` 最前面。`python/minisgl/__init__.py` 是刻意保留的：原仓库是 namespace package，这里需要 `__init__.py` 来阻止 Python 把两个目录合并成同一个包，否则你没写的模块会悄悄回退到原仓库。

**本机已知限制（2026-10-26 实测）**

- `sgl_kernel` 只有 sm100 构建，在 sm_89（4060）上 import 失败。
- 因此原仓库的 `--attention-backend fa` 和 fused MoE 不可用；`auto` 会选 `fi`（flashinfer 0.7.0），这条路径实测可用。
- M2 你自己写的 PyTorch paged attention 是第二选择，也是理解 page table 的主路径。

## 2. 工作方式

每一级固定四步：

1. **只读接口**：打开对应 `base.py` / 数据结构，不读实现。
2. **合上参考，自己写**：卡住超过 30 分钟再看原实现。
3. **跑验收**：与 HF / 原仓库 / 上一级产物对比。
4. **写 `notes/Mx.md`**：画数据流图，回答该级的口述题。

三条铁律：

- 接口与原仓库一致，实现可以先朴素。
- 每个“优化”前后必须输出一致；不一致就是 bug，不是“误差”。
- 不复制原仓库代码。看完实现后合上文件，凭理解重写。

## 3. 路线图

主路径是计算层：M0 → M1 → … → M9。控制面练习（C0–C8）暂时搁置，等 M1–M3 跑通真实模型后，再作为可选支线做。

| 级别 | 新增机制 | 预计 | 状态 |
|---|---|---|---|
| M0 | 参照系与环境 | 0.5–1 天 | ☑ |
| M1 | 单序列 Transformer | 2–3 天 | ☑ |
| M2 | KV cache + 分页 attention | 3–4 天 | ☑ |
| M3 | 批处理 + prefill/decode + 采样 | 3 天 | ☑ |
| M4 | 调度器 + chunked prefill | 4 天 | ☑ |
| M5 | Radix cache | 5 天 | ☑ |
| M6 | Engine 完整化 + CUDA graph | 3 天 | ☐ |
| M7 | 多进程服务 | 3–4 天 | ☑ |
| M8 | Overlap scheduling | 2–3 天 | ☑ |
| M9 | Tensor Parallel（理解级） | 2–3 天 | ☑ |
| M10 | Kernel / MoE（选做） | 选做 | ☐ |

核心主线约 30–35 个专注日。

---

## M0 参照系与环境（0.5–1 天）

**目标**：在写任何模型代码之前，先有一个“已知正确”的参照系统和一套对比工具。

**做什么**

- [x] `scripts/env_check.py` 全部通过
- [x] 跑通原仓库：`scripts/run_ref.sh oracle/original_generate.py --prompt "The capital of France is" --max-new-tokens 8`
- [x] 跑通 HF：`scripts/run_ref.sh oracle/hf_generate.py --prompt "The capital of France is" --max-new-tokens 8`
- [x] 对比：`scripts/run_ref.sh scripts/compare_tokens.py oracle/out/hf.json oracle/out/original.json --model Qwen/Qwen3-0.6B`
- [x] 原仓库连跑两次，输出完全一致（确定性基线）
- [x] 记录首次运行耗时、显存占用
- [x] 生成 M1 要用的 logits 参照：`scripts/run_ref.sh oracle/hf_logits.py --prompt "The capital of France is"`

**8GB 卡的建议参数**

- 原仓库：`--memory-ratio 0.5 --cuda-graph-max-bs 0`（先关 CUDA graph，减少显存峰值）
- 如果 flashinfer JIT 太慢或 OOM：先只跑 HF 参照，M2 你自己写的 PyTorch 后端就是 fallback。

**对照原仓库的文件**

- `python/minisgl/llm/llm.py`：离线调用入口
- `python/minisgl/server/launch.py`、`server/args.py`：进程与参数
- `docs/structures.md`：全局数据流（先看，不背）

**验收**

- 两次原仓库运行 token 序列完全一致。
- HF 与原仓库的 greedy 输出“基本一致”；记录首个不一致位置和原因（bf16 下允许偶发分歧）。

**口述题**

1. 一次 greedy 请求，从文本到 token 经过哪些函数/进程？
2. 为什么同一 prompt 两次 greedy 必须完全一致？哪些地方会破坏它？
3. HF 和原仓库都用 bf16，为什么输出仍可能不同？

---

## 可选支线：控制面（C0–C8，暂停）

> 现在不走这条线。等 M1–M3 有真实模型后，再用它理解调度逻辑。

这一段只有一条规则：**不 import torch，不碰 GPU**。用一个 `FakeModel`（下一个 token 由确定性函数生成）代替真实计算，专注请求生命周期、队列、批次、预算、缓存这些逻辑。C8 收口后，再把真实模型接进来。

练习代码放在 `playground/`，每个文件独立可运行：

```bash
python3 playground/c0_single_loop.py
```

### C0 单请求生成循环（0.5 天）

- **目标**：一个请求，反复“生成一个 token、追加、检查终止”。
- **产出**：`playground/c0_single_loop.py`
- **验收**：输出确定；每步打印当前序列长度。
- **口述**：终止条件有哪些？每一步都在重算什么？

### C1 多请求队列（0.5 天）

- **目标**：多个请求排队，先按 FIFO 逐个完成。
- **产出**：`playground/c1_queue.py`
- **验收**：打印每个请求的开始/结束 step 和总 step 数。
- **口述**：逐个处理时 GPU 在等什么？等待队列和运行队列的区别？

### C2 静态批处理（1 天）

- **目标**：一个 step 同时处理一整批请求；短请求结束后 slot 仍被占着。
- **产出**：`playground/c2_static_batch.py`
- **验收**：总 step 数等于最长请求长度；观察 padding 浪费。
- **口述**：静态批的浪费在哪？padding 是什么？

### C3 连续批处理（2 天）

- **目标**：请求完成立即释放 slot，从等待队列补新请求。
- **产出**：`playground/c3_continuous_batch.py`
- **验收**：打印每步的 running / waiting 集合；总 step 数少于 C2。
- **口述**：新请求加入时为什么要先 prefill？它怎么和正在 decode 的请求共存？

### C4 prefill / decode 与 token budget（2 天）

- **目标**：区分 prefill（一次算完 prompt）和 decode（每步 1 token）；每步给 prefill 一个 token 预算。
- **产出**：`playground/c4_prefill_decode.py`
- **验收**：长 prompt 的 prefill 被预算限制；decode 不受影响。
- **口述**：prefill 为什么是 compute-bound、decode 为什么是 memory-bound？为什么 prefill 要限预算？

### C5 chunked prefill（2 天）

- **目标**：长 prompt 切成多个 chunk，跨 step 完成，chunk 中间不采样。
- **产出**：`playground/c5_chunked_prefill.py`
- **验收**：chunk 连续；chunk 完成前不出 token；最终输出与不分块一致。
- **口述**：chunk 边界怎么定？`cached_len` / `device_len` 在每步怎么变？

### C6 分页 KV 分配器（纯 Python，2–3 天）

- **目标**：用整数 page id 模拟 KV 池，实现 allocate / free / 页表 / OOM 处理。
- **产出**：`playground/c6_paged_allocator.py`
- **验收**：分配释放后页不泄漏；OOM 时有明确策略；能算内部/外部碎片。
- **口述**：为什么用固定大小页？page table 存的是页号还是 token 位置？

### C7 Radix cache（纯 Python，3–4 天）

- **目标**：前缀树 + match / insert / lock / evict，输出“命中长度 + page id 列表”。
- **产出**：`playground/c7_radix_cache.py`
- **验收**：共享前缀命中；锁定节点不被淘汰；LRU 顺序正确。
- **口述**：为什么需要 lock / 引用计数？为什么从叶子开始淘汰？

### C8 接口收口（2 天）

- **目标**：把 C0–C7 的逻辑搬进 `python/minisgl/` 的原仓库目录结构，仍用 FakeModel；定义 `ModelBackend` 接口。
- **产出**：`core.py`、`scheduler/`、`kvcache/` 骨架 + `playground/fake_backend.py`。
- **验收**：用 FakeModel 跑通完整请求生命周期。
- **口述**：真实 `Batch` 还缺哪些字段（`input_ids` / `positions` / `out_loc` / `attn_metadata`）？哪些 C 阶段就能定下来？

---

## M1 单序列 Transformer（2–3 天）

**目标**：不碰 KV cache、不碰 batch，先让 Qwen3-0.6B 的一次完整前向输出正确。

**写什么**

- `python/minisgl/models/config.py`：HF config → `ModelConfig`
- `python/minisgl/models/weight.py`：safetensors 加载 + 参数名映射
- `python/minisgl/layers/norm.py`：RMSNorm
- `python/minisgl/layers/rotary.py`：RoPE
- `python/minisgl/layers/linear.py`：先只写 `LinearReplicated`
- `python/minisgl/layers/embedding.py`：token embedding
- `python/minisgl/layers/activation.py`：`silu_and_mul`
- `python/minisgl/models/qwen3.py`：28 层 decoder，attention 用 `F.scaled_dot_product_attention(is_causal=True)`

**对照原仓库**

- 只读：`models/config.py` 的字段映射、`models/weight.py` 的名字映射、`layers/rotary.py` 的 cos/sin 布局
- 不读：`layers/linear.py` 的并行实现（M9 再读）

**验收**

- 最后一个位置的 logits 与 `oracle/hf_logits.py` 对齐：
  - bf16：`atol=1e-2`，且 argmax 一致
  - fp32（更严格）：`atol=1e-5`
- greedy 生成 8 个 token，与 HF 完全一致。

**口述题**

1. RMSNorm 和 LayerNorm 的差别？为什么 LLM 普遍用 RMSNorm？
2. RoPE 作用在哪些维度？`cos/sin` 的 shape 和对 `q/k` 的广播方式？
3. Qwen3 的 16 Q heads / 8 KV heads 在 reshape 时怎么对应？为什么能这样省显存？
4. Qwen3 的 `q_norm` / `k_norm` 加在哪里？去掉会怎样？
5. `tie_word_embeddings=True` 对 `lm_head` 意味着什么？

---

## M2 KV cache 与分页 attention（3–4 天）

**目标**：把“每次重算整段”变成“只算新增 token”，并引入 page table。

**写什么**

- `python/minisgl/kvcache/base.py`：`BaseKVCachePool`、`BaseCacheHandle`
- `python/minisgl/kvcache/mha_pool.py`：按层分配 K/V 池
- `python/minisgl/attention/base.py`：`BaseAttnBackend`、`BaseAttnMetadata`
- `python/minisgl/attention/torch_ref.py`（自己新增）：按 page table gather K/V 的 PyTorch 实现
- `python/minisgl/layers/attention.py`：`AttentionLayer`
- `python/minisgl/core.py`：先引入 `Context.page_table`

**关键形状**

- K/V 池：`[num_pages, page_size, num_kv_heads, head_dim]`
- page table：`[max_running_req, max_seq_len]`，存的是 token 在池中的线性位置
- `out_loc`：本步要写入的位置

**对照原仓库**

- `kvcache/base.py` 的接口语义
- `kvcache/naive_cache.py` 先看朴素实现，再看 `mha_pool.py`
- `attention/base.py` 的 metadata 生命周期

**验收**

- 同一 prompt 的输出 token 与 M1 完全一致。
- `page_size` 从 1 改到 16，输出不变。
- 显存里 K/V 池的大小符合手算值。

**口述题**

1. 没有 KV cache 时，第 N 个 token 的计算量是多少？有了之后呢？
2. page table 里存的是页号还是 token 位置？为什么？
3. prefill 和 decode 的 attention 在 shape 上有什么本质差别？
4. 为什么 decode 是 memory-bound，而 prefill 是 compute-bound？

---

## M3 批处理 + prefill/decode + 采样（3 天）

**目标**：一次 forward 处理多条请求；把数据结构收敛到原仓库的 `Req/Batch/Context`。

**写什么**

- `python/minisgl/core.py`：`Req`、`Batch`、`Context`、`SamplingParams`，以及全局 ctx
- `python/minisgl/engine/sample.py`：greedy / temperature / top-k / top-p
- `python/minisgl/engine/engine.py`：最小版本，只做 `forward_batch`
- `python/minisgl/scheduler/prefill.py`、`decode.py`：最小调度（先不做 chunk）

**关键点**

- prefill：每条请求 `extend_len` 不同，用 `cu_seqlens` / varlen
- decode：每条请求 q_len=1，可以拼成一个 batch
- `complete_one()`：把本步算出的 token 追加进序列

**验收**

- N 条请求一次 batch forward 的结果 == 逐条 forward 的结果。
- 采样参数开关正确；greedy 与 M2 一致。
- 同一 seed 下 temperature>0 的结果可复现。

**口述题**

1. prefill 的 batch 里，不同长度请求怎么在一条 attention 调用里处理？
2. 为什么 decode 时可以把所有请求拼成一个 batch，而 prefill 不能简单拼？
3. top-k / top-p 的先后顺序？temperature 作用在哪一步？
4. `Req` 的 `cached_len` / `device_len` / `max_device_len` 分别是什么？

---

## M4 调度器 + chunked prefill（4 天）

**目标**：让请求连续到达、连续完成，而不是等一批做完再做下一批。

**写什么**

- `python/minisgl/scheduler/config.py`：`SchedulerConfig`
- `python/minisgl/scheduler/prefill.py`：等待队列、prefill 预算、chunk 切分
- `python/minisgl/scheduler/decode.py`：运行队列
- `python/minisgl/scheduler/scheduler.py`：主循环（先 `normal_loop`，M8 再加 overlap）

**关键点**

- 调度顺序：prefill 优先，但 decode 不能被无限饿死
- chunked prefill：长 prompt 切成不超过 `max_extend_tokens` 的块
- `ChunkedReq`：一个请求分多步 prefill，中间不能采样

**验收**

- 长短 prompt 混合：短请求的完成时间不会被长请求无限拖后。
- 开/关 chunked prefill，最终输出一致。
- 记录吞吐与峰值显存。

**口述题**

1. 为什么 chunked prefill 能降低峰值显存？代价是什么？
2. prefill 和 decode 谁优先？如果 decode 一直优先会怎样？
3. 一个被 chunk 的请求，`cached_len` 和 `device_len` 在每步怎么变？

---

## M5 Radix cache（5 天）

**目标**：跨请求复用相同前缀的 KV，且能安全淘汰。

**写什么**

- `python/minisgl/kvcache/radix_cache.py`：前缀树、`match_prefix`、`insert_prefix`、`lock_handle`、`evict`
- `python/minisgl/scheduler/cache.py`：`CacheManager`，负责页分配与缓存交互
- `python/minisgl/scheduler/table.py`：`TableManager`，负责 `table_idx` 与 token pool

**关键点**

- 树的边是 token 序列，节点持有 KV 池中的位置
- `lock` / 引用计数：正在用的前缀不能被淘汰
- LRU 淘汰：只淘汰 unlocked 的叶子
- `cached_len`：命中前缀的长度，决定本次要算多少

**验收**

- 两个共享前缀的请求，第二个请求的 `cached_len > 0`，且输出与不共享时一致。
- 构造超过容量的请求序列，触发淘汰，系统不崩溃、输出正确。
- 参考 `tests/core/test_cache_allocate.py` 自己写单测。

**口述题**

1. radix cache 和操作系统页缓存有什么相似/不同？
2. 为什么需要 lock？只靠引用计数不够吗？
3. 淘汰时为什么从叶子开始？一个被 lock 的祖先怎么办？
4. 命中前缀后，新请求的 page table 怎么和旧请求共享物理页？

---

## M6 Engine 完整化 + CUDA graph（3 天）

**目标**：把模型、KV 池、attention 后端、采样器组装成 `Engine`，并用 CUDA graph 消除 decode 的 launch 开销。

**写什么**

- `python/minisgl/engine/engine.py`：meta device 初始化、权重加载、按剩余显存算页数、page table
- `python/minisgl/engine/graph.py`：按 batch size 捕获/回放、静态 buffer、dummy req
- `python/minisgl/engine/config.py`：`EngineConfig`

**关键点**

- CUDA graph 只用于 decode：输入 shape 固定
- 捕获时用 dummy req 填到目标 batch size
- 回放前把真实输入拷进静态 buffer

**验收**

- `cuda_graph_max_bs=0` 与默认值两种情况下，输出完全一致。
- 记录 decode 延迟变化（应该有可见下降）。
- 显存预算与手算一致。

**口述题**

1. 为什么 CUDA graph 不能用于 prefill？
2. 捕获时哪些东西必须是静态的？动态值怎么传进去？
3. dummy req 和 dummy page 的作用？
4. 为什么图捕获要按 `[1,2,4,8,...]` 这样的 batch size 列表做？

> 2026-11-07 进度：`EngineConfig` / `Engine.from_config` / `GraphRunner` 基础设施已完成；
> `torch_ref` 后端无法捕获 CUDA graph，真实图验收需要先接 FlashInfer（M10）。

---

## M7 多进程服务（3–4 天）

**目标**：把单进程 Engine 变成真实的 serving 系统。

**写什么**

- `python/minisgl/message/`：消息 dataclass 与序列化
- `python/minisgl/utils/mp.py`、`utils/zmq.py`：进程与 ZMQ 封装
- `python/minisgl/scheduler/io.py`：scheduler 的收发
- `python/minisgl/tokenizer/`：tokenize / detokenize worker
- `python/minisgl/server/launch.py`：拉起所有进程
- `python/minisgl/server/api_server.py`：OpenAI 兼容接口
- `python/minisgl/llm/llm.py`：进程内 `LLM` 类（先做这个，再做多进程）

**验收**

- `curl -N` 能看到逐 token 流式输出。
- shell 模式可用。
- 进程拓扑与 `docs/structures.md` 一致。

**口述题**

1. 一个请求从 HTTP 进入到 token 返回，经过哪些进程？
2. 为什么 detokenizer 要单独一个进程？它怎么处理 UTF-8 半个字符？
3. rank 0 和其他 rank 的消息流有什么不同？
4. 为什么用 ZMQ 而不是直接 Python 队列？

---

## M8 Overlap scheduling（2–3 天）

**目标**：用当前 batch 的 GPU 计算时间掩盖下一 batch 的 CPU 调度时间。

**写什么**

- `scheduler.py` 里的 `normal_loop` 和 `overlap_loop`
- 两个 CUDA stream + event 同步
- 上一 batch 结果的处理与下一 batch 的调度重叠

**验收**

- `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 开关下输出完全一致。
- 吞吐有可测提升。
- 没有 use-after-free / 重复 free。

**口述题**

1. 具体哪两段时间被重叠了？
2. 为什么需要两个 stream？同步点在哪？
3. 为什么会出现“请求被 free 两次”？怎么避免？
4. token pool 的 write mapping 为什么要在调度时就算好？

---

## M9 Tensor Parallel（理解级，2–3 天）

**目标**：代码写出来、`tp=1` 跑通；能讲清 `tp>1` 时每个张量怎么切。

**写什么**

- `python/minisgl/distributed/info.py`：`DistributedInfo`
- `python/minisgl/distributed/impl.py`：all-reduce / all-gather
- `python/minisgl/utils/mp.py`：进程组
- `python/minisgl/layers/linear.py`：`LinearColParallelMerged`、`LinearRowParallel`、`LinearQKVMerged`、`LinearOProj`
- `python/minisgl/layers/embedding.py`：vocab parallel

**验收**

- [x] `tp=1` 输出与 M6 完全一致。
- [x] 用 world_size=1 的进程组跑通集合通信单测。
- [x] 能画出 QKV / O / gate_up / down 的切分轴（见 `notes/M9.md`）。
- [x] 额外验收：CPU Gloo 两 rank tiny Qwen3 对齐 HF / TP=1，覆盖 KV 复制、词表 padding 与随机采样广播。

范围：只支持 WORLD TP 组；Service 不自动启动多个 rank。未实测 NCCL 多 GPU 或 TP 性能，详见 `PROGRESS.md`。

**口述题**

1. Column parallel 和 Row parallel 分别切哪个维度？为什么这样配对？
2. all-reduce 发生在哪些层之后？
3. vocab parallel embedding 为什么需要 all-reduce / all-gather？
4. GQA 的 KV heads 不能被 TP size 整除时怎么办？

---

## M10 Kernel / MoE（选做）

**目标**：理解原仓库的 kernel 层，但不重写 FA。

**做什么**

- 读 `python/minisgl/kernel/`：tvm-ffi JIT、`index.py`、`store.py`、`pynccl.py`
- 读 `python/minisgl/kernel/triton/fused_moe.py`
- 写一个 Triton 小算子（RMSNorm 或 `silu_and_mul`），与 torch 对齐
- MoE 只读：Qwen3-0.6B 是 dense，本机也没有能跑的 MoE 模型

**口述题**

1. tvm-ffi 在这里解决什么问题？
2. pynccl 相比 torch.distributed 的 all-reduce 优势是什么？
3. fused MoE 的 token routing 在 kernel 里怎么实现？

---

## 4. 验收矩阵

| 对照对象 | 用途 | 严格度 |
|---|---|---|
| HF transformers（同 dtype、同 attention 实现） | 模型正确性 | logits `atol=1e-2`（bf16）/ `1e-5`（fp32） |
| 原仓库 | 系统行为 | greedy token 完全一致；不一致要能解释 |
| 上一级产物 | 重构/优化不改变语义 | token 完全一致 |
| 手算显存/页数 | 资源管理 | 数量级一致 |

**关于 bf16 分歧**：HF 用 SDPA/eager，原仓库用 FlashInfer，两者都是 bf16，logits 可能有 1e-2 量级差异，greedy 偶尔翻 argmax。这不是 bug。要严格对齐时，双方都用 fp32 + 相同的 attention 实现。

## 5. 目录约定

```
mini-sglang-rebuild/
├── ROADMAP.md          # 本文件
├── PROGRESS.md         # 进度、验证结果、卡点
├── pyproject.toml      # 与原仓库一致（包名 minisgl）
├── python/minisgl/     # 目录结构逐个对齐原仓库
├── tests/              # 自己写的验收测试
├── oracle/             # 跑 HF / 原仓库生成参照
│   └── out/            # 参照输出（gitignore）
├── scripts/            # env_check / compare / run_ref / run_rebuild
└── notes/              # M0.md ... M9.md，自己的讲解与数据流图
```
