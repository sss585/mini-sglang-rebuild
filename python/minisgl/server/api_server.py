"""OpenAI 兼容的 HTTP 接口（M7 最小版）。

支持：

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`
  - `stream=false`：一次性返回完整文本
  - `stream=true`：SSE，逐 token 输出

注意：M7 的 Service 是串行化的（一把锁），并发请求会排队；
M8 再处理重叠调度。
"""

from __future__ import annotations

import json
import time
import uuid
from typing import List

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from minisgl.core import SamplingParams


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "minisgl"
    messages: List[ChatMessage]
    max_tokens: int = 128
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    stream: bool = False


def _make_params(req: ChatCompletionRequest) -> SamplingParams:
    return SamplingParams(
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        ignore_eos=req.ignore_eos,
        max_tokens=req.max_tokens,
    )


def create_app(service) -> FastAPI:
    app = FastAPI(title="mini-sglang")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": "minisgl",
                    "object": "model",
                    "owned_by": "mini-sglang",
                }
            ],
        }

    @app.post("/v1/chat/completions")#完成
    def chat_completions(req: ChatCompletionRequest):
        messages = [m.model_dump() for m in req.messages]
        params = _make_params(req)
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        if not req.stream:
            text = service.generate(messages, params)[0]["text"]
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }

        def event_stream():
            for _uid, piece, finished in service.generate_stream(
                messages, params
            ):
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": "stop" if finished else None,
                        }
                    ],
                }
                yield (
                    "data: "
                    + json.dumps(chunk, ensure_ascii=False)
                    + "\n\n"
                )
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def run_api_server(service, host: str, port: int) -> None:
    import uvicorn

    app = create_app(service)
    uvicorn.run(app, host=host, port=port, log_level="warning")


__all__ = [
    "create_app",
    "run_api_server",
    "ChatCompletionRequest",
    "ChatMessage",
]
