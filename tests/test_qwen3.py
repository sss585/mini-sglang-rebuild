"""M1/M2 总验收：完整 Qwen3-0.6B 前向 + KV cache。

对照：
1. oracle/out/hf_logits_bf16.npz 的最后一个位置 logits（bf16, atol=1e-2）
2. oracle/out/hf.json 的 8 个 greedy token
3. page_size=1 与 page_size=16 输出一致

运行：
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
from minisgl.models.runner import SimpleRunner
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
_CONFIG: ModelConfig | None = None
_DEVICE: torch.device | None = None


def get_model() -> tuple[Qwen3ForCausalLM, ModelConfig, torch.device]:
    """加载并缓存模型（多个测试共用，避免重复读 1.2GB 权重）。"""
    global _MODEL, _CONFIG, _DEVICE
    if _MODEL is not None:
        return _MODEL, _CONFIG, _DEVICE  # type: ignore[return-value]

    if not torch.cuda.is_available():
        raise RuntimeError("test_qwen3 需要 CUDA")

    _DEVICE = torch.device("cuda")
    hf_config = Qwen3Config.from_pretrained(MODEL_PATH, local_files_only=True)
    _CONFIG = ModelConfig.from_hf(hf_config)

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(_DEVICE):
            model = Qwen3ForCausalLM(_CONFIG)
    finally:
        torch.set_default_dtype(old_dtype)

    model.load_state_dict(dict(load_weight(MODEL_PATH, _DEVICE)))
    _MODEL = model
    return model, _CONFIG, _DEVICE


def run_greedy(
    model: Qwen3ForCausalLM,
    config: ModelConfig,
    device: torch.device,
    input_ids: torch.Tensor,
    *,
    page_size: int,
    max_new_tokens: int = 8,
) -> list[int]:
    """prefill + 逐 token decode，返回新生成的 token。"""
    runner = SimpleRunner(
        model,
        config,
        device=device,
        dtype=torch.bfloat16,
        page_size=page_size,
        max_seq_len=32,
    )

    prompt = input_ids.detach().cpu().view(-1)
    prompt_len = prompt.numel()
    ids = prompt.tolist()

    with torch.inference_mode():
        logits = runner.prefill(prompt)
        for step in range(max_new_tokens):
            token = int(logits[-1].argmax().item())
            ids.append(token)
            if step + 1 < max_new_tokens:
                logits = runner.decode(token)

    return ids[prompt_len:]


def test_logits_match_hf_bf16() -> None:
    model, config, device = get_model()
    data = np.load(REF_LOGITS)
    input_ids = torch.from_numpy(data["input_ids"]).long()  # [P]

    runner = SimpleRunner(
        model,
        config,
        device=device,
        dtype=torch.bfloat16,
        page_size=1,
        max_seq_len=32,
    )
    with torch.inference_mode():
        logits = runner.prefill(input_ids)

    ours = logits[-1].float().cpu()
    ref = torch.from_numpy(data["logits_last"])

    max_diff = (ours - ref).abs().max().item()
    print(f"  max |logits diff| = {max_diff:.4f}")

    assert torch.allclose(ours, ref, atol=1e-2, rtol=1e-2), max_diff
    assert ours.argmax().item() == ref.argmax().item()


def test_greedy_matches_hf() -> None:
    model, config, device = get_model()
    data = np.load(REF_LOGITS)
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    input_ids = torch.from_numpy(data["input_ids"]).long()
    ours = run_greedy(model, config, device, input_ids, page_size=1)

    print(f"  ours = {ours}")
    print(f"  hf   = {hf['output_ids']}")
    assert ours == hf["output_ids"]


def test_page_size_does_not_change_tokens() -> None:
    model, config, device = get_model()
    data = np.load(REF_LOGITS)
    input_ids = torch.from_numpy(data["input_ids"]).long()

    tokens_1 = run_greedy(model, config, device, input_ids, page_size=1)
    tokens_16 = run_greedy(model, config, device, input_ids, page_size=16)

    print(f"  page_size=1  = {tokens_1}")
    print(f"  page_size=16 = {tokens_16}")
    assert tokens_1 == tokens_16


def main() -> None:
    test_logits_match_hf_bf16()
    test_greedy_matches_hf()
    test_page_size_does_not_change_tokens()
    print("ALL PASS")


if __name__ == "__main__":
    main()
