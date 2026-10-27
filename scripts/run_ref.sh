#!/usr/bin/env bash
# 用原仓库（参考答案）运行。
#
#   scripts/run_ref.sh oracle/original_generate.py --prompt "hello"
#
# 可用环境变量覆盖：
#   MINISGL_REF     原仓库路径
#   MINISGL_PYTHON  Python 解释器
set -euo pipefail

REF="${MINISGL_REF:-/home/sxs/all_code/python/mini-sglang}"
PY="${MINISGL_PYTHON:-/home/sxs/miniconda3/envs/mini-infer/bin/python}"

export PYTHONPATH="$REF/python${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" "$@"
