"""M7: OpenAI 兼容 HTTP 接口（需要 GPU + 模型 + fastapi/uvicorn）。

覆盖：
1. POST /v1/chat/completions（非流式）
2. POST /v1/chat/completions（stream=true，SSE）
3. GET /v1/models

运行：
    scripts/run_rebuild.sh tests/test_api.py
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import torch
import uvicorn

from _model import MODEL_PATH
from minisgl.engine import EngineConfig
from minisgl.server import Service
from minisgl.server.api_server import create_app

ROOT = Path(__file__).resolve().parents[1]
REF_TOKENS = ROOT / "oracle/out/hf.json"


def make_config() -> EngineConfig:
    return EngineConfig(
        model_path=MODEL_PATH,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        page_size=1,
        max_running_req=2,
        max_seq_len=16,
        num_pages=64,
        cuda_graph_max_bs=0,
    )


def _post(url: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=120)


def test_api() -> None:
    hf = json.loads(REF_TOKENS.read_text(encoding="utf-8"))

    with Service(
        MODEL_PATH, make_config(), startup_timeout=180
    ) as service:
        app = create_app(service)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=0,
                log_level="warning",
            )
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        # 等 uvicorn 真正 bind 端口
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started, "uvicorn 没有启动"
        port = server.servers[0].sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        payload = {
            "model": "minisgl",
            "messages": [{"role": "user", "content": hf["prompt"]}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": False,
        }
        with _post(base + "/v1/chat/completions", payload) as resp:
            body = json.loads(resp.read())
        non_stream = body["choices"][0]["message"]["content"]
        print(f"  non-stream = {non_stream!r}")
        assert non_stream

        payload["stream"] = True
        pieces = []
        with _post(base + "/v1/chat/completions", payload) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                pieces.append(
                    chunk["choices"][0]["delta"]["content"]
                )
        streamed = "".join(pieces)
        print(f"  stream     = {streamed!r}")
        assert streamed == non_stream

        with urllib.request.urlopen(
            base + "/v1/models", timeout=30
        ) as resp:
            models = json.loads(resp.read())
        assert models["data"][0]["id"] == "minisgl"

        server.should_exit = True
        thread.join(timeout=20)


def main() -> None:
    test_api()
    print("ALL PASS")


if __name__ == "__main__":
    main()
