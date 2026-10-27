# 控制面练习（C0–C8）

规则：**这里不 import torch，不碰 GPU**。用 `FakeModel` 代替真实计算，只练请求生命周期、队列、批次、预算、缓存。

每个文件独立可运行：

```bash
python3 playground/c0_single_loop.py
python3 playground/c1_queue.py
...
```

| 文件 | 主题 | 对应原仓库 |
|---|---|---|
| `c0_single_loop.py` | 单请求生成循环 | `core.py:Req`、`scheduler.py:run_forever` |
| `c1_queue.py` | 多请求队列 | `scheduler/prefill.py` 的等待队列 |
| `c2_static_batch.py` | 静态批处理 | `core.py:Batch`（简化） |
| `c3_continuous_batch.py` | 连续批处理 | `scheduler/scheduler.py` |
| `c4_prefill_decode.py` | prefill / decode + 预算 | `scheduler/prefill.py`、`decode.py` |
| `c5_chunked_prefill.py` | chunked prefill | `scheduler/prefill.py:ChunkedReq` |
| `c6_paged_allocator.py` | 分页 KV 分配 | `scheduler/table.py`、`kvcache/mha_pool.py` |
| `c7_radix_cache.py` | Radix cache | `kvcache/radix_cache.py` |

C8 会把这里验证过的逻辑搬进 `python/minisgl/`，接口对齐原仓库。
