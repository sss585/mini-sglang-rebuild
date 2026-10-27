#!/usr/bin/env bash
# 用本重写仓库运行，保证 `import minisgl` 解析到本仓库。
#
#   scripts/run_rebuild.sh scripts/env_check.py
#   scripts/run_rebuild.sh -m minisgl --model-path Qwen/Qwen3-0.6B
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${MINISGL_PYTHON:-/home/sxs/miniconda3/envs/mini-infer/bin/python}"

export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" "$@"
