"""进程内 LLM 入口（M7）。

这是多进程服务之前的“单进程版本”：

    prompt -> tokenizer -> Scheduler/Engine -> token ids -> detokenizer

和原仓库 `LLM.generate()` 的行为对齐：

- 支持 str prompt；
- 支持 list[int] token prompt；
- 支持 OpenAI 风格 messages（走 chat template）；
- 非流式：一次返回文本和 token ids；
- 输出里不包含 EOS。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import torch

from minisgl.core import SamplingParams
from minisgl.engine import Engine, EngineConfig
from minisgl.scheduler import Scheduler, SchedulerConfig
from minisgl.tokenizer import (
    DetokenizeManager,
    TokenizeManager,
    load_tokenizer,
)


class LLM:
    def __init__(
        self,
        model_path: str,
        dtype: torch.dtype = torch.bfloat16,
        *,
        engine: Engine | None = None,
        engine_config: EngineConfig | None = None,
    ) -> None:
        self.model_path = model_path
        self.tokenizer = load_tokenizer(model_path)
        self.tokenize_manager = TokenizeManager(self.tokenizer)
        self.detokenize_manager = DetokenizeManager(self.tokenizer)

        if engine is None:
            if engine_config is None:
                engine_config = EngineConfig(
                    model_path=model_path,
                    dtype=dtype,
                )
            engine = Engine.from_config(engine_config)
        self.engine = engine
        self.scheduler = Scheduler(
            engine,
            SchedulerConfig(eos_token_id=self.tokenizer.eos_token_id),
        )

        self._next_uid = 0

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _tokenize_one(
        self,
        prompt: str | List[int] | List[Dict[str, str]],
    ) -> torch.Tensor:
        if isinstance(prompt, str) or (
            isinstance(prompt, list) and prompt and isinstance(prompt[0], dict)
        ):
            from minisgl.message import TokenizeMsg

            msg = TokenizeMsg(
                uid=-1,
                text=prompt,
                sampling_params=SamplingParams(),
            )
            return self.tokenize_manager.tokenize([msg])[0]#单个转token
        return torch.tensor(prompt, dtype=torch.long)

    def _normalize_prompts(self, prompts):
        if isinstance(prompts, str):
            return [prompts]
        if isinstance(prompts, torch.Tensor):
            return [prompts.view(-1).tolist()]
        # list[int] 当成一条 prompt
        if isinstance(prompts, list) and prompts and isinstance(
            prompts[0], int
        ):
            return [prompts]
        return list(prompts)

    # ------------------------------------------------------------------
    # 生成
    # ------------------------------------------------------------------
    def generate(
        self,
        prompts,
        sampling_params: SamplingParams
        | List[SamplingParams]
        | None = None,
    ) -> List[Dict[str, object]]:
        # 按输入顺序，加入后先编码，run完按顺序取结果，解码输出
        prompts = self._normalize_prompts(prompts)
        if len(prompts) == 0:
            return []

        if sampling_params is None:
            sampling_params = SamplingParams()
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        assert len(sampling_params) == len(prompts)

        uids: List[int] = []
        used_params: List[SamplingParams] = []

        for prompt, params in zip(prompts, sampling_params):

            input_ids = self._tokenize_one(prompt)
            assert input_ids.numel() > 0, "prompt 不能为空"

            # 不能超过 engine 的最大序列长度
            room = self.engine.max_seq_len - input_ids.numel()
            assert room > 0, (
                f"prompt 长度 {input_ids.numel()} 超过 "
                f"max_seq_len {self.engine.max_seq_len}"
            )
            if params.max_tokens > room:
                params = replace(params, max_tokens=room)

            uid = self.scheduler.add_request(
                input_ids, params, uid=self._next_uid
            )
            self._next_uid += 1
            uids.append(uid)#按序号加入，再按序号取
            used_params.append(params)

        outputs = self.scheduler.run()#一直跑到完成

        results: List[Dict[str, object]] = []
        for uid, params in zip(uids, used_params):
            token_ids = list(outputs.get(uid, []))

            # 和原仓库一致：EOS 不放进输出 token
            if (
                token_ids
                and token_ids[-1] == self.tokenizer.eos_token_id
                and not params.ignore_eos
            ):
                token_ids = token_ids[:-1]#eof不放入

            text = self.tokenizer.decode(
                token_ids, skip_special_tokens=False
            )
            results.append({"text": text, "token_ids": token_ids})
            # 按序号取出后，添加
        return results


__all__ = ["LLM"]
