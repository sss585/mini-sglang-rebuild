#!/usr/bin/env python3
"""M0 环境自检：只读，不修改任何东西。

    scripts/run_rebuild.sh scripts/env_check.py
"""

from __future__ import annotations

import importlib
import platform
import sys

MODEL_ID = "Qwen/Qwen3-0.6B"


def main() -> None:
    print("=" * 68)
    print(f"python     : {sys.version.split()[0]}")
    print(f"executable : {sys.executable}")
    print(f"platform   : {platform.platform()}")
    print("=" * 68)

    try:
        import torch

        print(f"torch      : {torch.__version__} (cuda {torch.version.cuda})")
        print(f"cuda avail : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                print(
                    f"gpu[{i}]     : {prop.name} sm_{prop.major}{prop.minor} "
                    f"total={total / 2**30:.1f}GiB free={free / 2**30:.1f}GiB"
                )
    except Exception as exc:  # noqa: BLE001
        print(f"torch      : FAILED ({exc})")

    print("-" * 68)
    for name in ("transformers", "flashinfer", "sgl_kernel", "zmq", "msgpack", "fastapi"):
        try:
            mod = importlib.import_module(name)
            print(f"{name:<12}: {getattr(mod, '__version__', 'ok')}")
        except Exception as exc:  # noqa: BLE001
            print(f"{name:<12}: MISSING ({exc})")

    print("-" * 68)
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            MODEL_ID,
            local_files_only=True,
            allow_patterns=["*.json", "*.safetensors", "*.txt"],
        )
        print(f"model cache: {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"model cache: NOT FOUND ({exc})")

    try:
        import minisgl

        print(f"minisgl    : {list(minisgl.__path__)}")
    except Exception as exc:  # noqa: BLE001
        print(f"minisgl    : import failed ({exc})")

    print("=" * 68)
    print("如果 minisgl 指向 mini-sglang-rebuild/python，说明本仓库已正确隔离。")


if __name__ == "__main__":
    main()
