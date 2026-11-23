"""启动多进程服务（M7）。

两种模式：

    # 交互式 shell，逐 token 流式输出
    python -m minisgl.server.launch --mode shell --model-path <local_path>

    # OpenAI 兼容 HTTP 服务
    python -m minisgl.server.launch --mode api --model-path <local_path> \
        --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse

import torch

from minisgl.core import SamplingParams
from minisgl.engine import EngineConfig

from .api_server import create_app
from .service import Service


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()#参数设置
    parser.add_argument("--mode", choices=["shell", "api"], default="shell")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--max-running-req", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--memory-ratio", type=float, default=0.5)
    parser.add_argument("--cuda-graph-max-bs", type=int, default=0)
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        model_path=args.model_path,
        dtype=torch.bfloat16,
        page_size=args.page_size,
        max_running_req=args.max_running_req,
        max_seq_len=args.max_seq_len,
        num_pages=args.num_pages,
        memory_ratio=args.memory_ratio,
        cuda_graph_max_bs=args.cuda_graph_max_bs,
    )


def run_shell(service: Service, max_tokens: int) -> None:
    print("mini-sglang shell. Ctrl-D / Ctrl-C 退出。")
    while True:
        try:
            prompt = input("\n> ")
        except EOFError:
            break
        except KeyboardInterrupt:
            print()
            break

        if not prompt.strip():
            continue

        try:
            for _uid, piece, _finished in service.generate_stream(
                prompt, SamplingParams(max_tokens=max_tokens)
            ):
                print(piece, end="", flush=True)
            print()
        except KeyboardInterrupt:
            print()
            break


def main() -> None:
    args = parse_args()
    config = make_config(args)
    service = Service(args.model_path, config)

    try:
        if args.mode == "shell":
            run_shell(service, args.max_tokens)
        else:
            app = create_app(service)
            import uvicorn

            uvicorn.run(
                app,
                host=args.host,
                port=args.port,
                log_level="warning",
            )
    finally:
        service.close()


if __name__ == "__main__":
    main()
