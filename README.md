# mini-sglang rebuild

从零重写 [mini-sglang](https://github.com/sgl-project/mini-sglang) 的学习仓库。

- 学习路线：[`ROADMAP.md`](./ROADMAP.md)
- 进度与验收记录：[`PROGRESS.md`](./PROGRESS.md)
- 原仓库（只读参考答案）：`/home/sxs/all_code/python/mini-sglang`

## 快速开始

```bash
# 1. 环境自检（应显示 minisgl 指向本仓库）
scripts/run_rebuild.sh scripts/env_check.py

# 2. 用原仓库生成参考答案
scripts/run_ref.sh oracle/original_generate.py \
  --prompt "The capital of France is" --max-new-tokens 8

# 3. 用 HF transformers 生成参考答案
scripts/run_ref.sh oracle/hf_generate.py \
  --prompt "The capital of France is" --max-new-tokens 8

# 4. 对比
scripts/run_ref.sh scripts/compare_tokens.py oracle/out/hf.json oracle/out/original.json \
  --model Qwen/Qwen3-0.6B
```

## 约定

- `python/minisgl/` 的目录、模块名、类名与原仓库一一对应。
- 实现可以先朴素，接口不简化。
- 每个优化前后输出必须一致。
- 不复制原仓库代码；卡住 30 分钟后再看参考实现。
