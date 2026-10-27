"""M1 总验收：完整 Qwen3-0.6B 前向。

对照：
1. oracle/out/hf_logits_bf16.npz 的最后一个位置 logits（bf16, atol=1e-2）
2. oracle/out/hf.json 的 8 个 greedy token

运行（此时应报 ModuleNotFoundError，这就是 RED）：
    scripts/run_rebuild.sh tests/test_qwen3.py

需要 GPU 和本地缓存的 Qwen3-0.6B。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3Config

from minisgl.models.config import ModelConfig
from minisgl.models.qwen3 import Qwen3ForCausalLM
from minisgl.models.weight import load_weight

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = os.environ.get(
    "MINISGL_MODEL_PATH",
    "/home/sxs/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
)
REF_LOGITS = ROOT / "oracle/out/hf_logits_bf16.npz"
REF_TOKENS = ROOT / "oracle/out/hf.json"

_MODEL: Qwen3ForCausalLM | None = None
_DEVICE: torch.device | None = None


def get_model() -> tuple[Qwen3ForCausalLM, torch.device]:
    """加载并缓存模型（两个测试共用，避免重复读 1.2GB 权重）。"""
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return _MODEL, _DEVICE  # type: ignore[return-value]

    if not torch.cuda.is_available():
        raise RuntimeError("test_qwen3 需要 CUDA")

    _DEVICE = torch.device("cuda")
    hf_config = Qwen3Config.from_pretrained(MODEL_PATH, local_files_only=True)
    config = ModelConfig.from_hf(hf_config)

    # 权重文件是 bf16；用默认 dtype 上下文让占位张量也是 bf16，
    # 这样 load_state_dict 的 dtype 检查才能通过。
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(_DEVICE):
            model = Qwen3ForCausalLM(config)
    finally:
        torch.set_default_dtype(old_dtype)

    model.load_state_dict(dict(load_weight(MODEL_PATH, _DEVICE)))
    _MODEL = model
    return model, _DEVICE


def test_logits_match_hf_bf16() -> None:
    model, device = get_model()
    data = np.load(REF_LOGITS)
    input_ids = torch.from_numpy(data["input_ids"]).to(device).unsqueeze(0)  # [1, S]

    with torch.inference_mode():
        logits = model(input_ids)

    ours = logits[0, -1].float().cpu()
    ref = torch.from_numpy(data["logits_last"])

    max_diff = (ours - ref).abs().max().item()
    print(f"  max |logits diff| = {max_diff:.4f}")

    assert torch.allclose(ours, ref, atol=1e-2, rtol=1e-2), max_diff
    assert ours.argmax().item() == ref.argmax().item()


def test_greedy_matches_hf() -> None:
    model, device = get_model()
    data = np.load(REF_LOGITS)
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    ids = data["input_ids"].tolist()
    prompt_len = len(ids)

    # M1 还没有 KV cache，每一步都重算整段；长度很短，速度可以接受。
    for _ in range(8):
        with torch.inference_mode():
            logits = model(torch.tensor([ids], device=device))
        ids.append(int(logits[0, -1].argmax().item()))

    ours = ids[prompt_len:]
    print(f"  ours = {ours}")
    print(f"  hf   = {hf['output_ids']}")
    assert ours == hf["output_ids"]


def main() -> None:
    test_logits_match_hf_bf16()
    test_greedy_matches_hf()
    print("ALL PASS")


if __name__ == "__main__":
    main()
