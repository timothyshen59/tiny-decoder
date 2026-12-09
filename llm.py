"""Text generation API for the offline CPU engine."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

from transformers import AutoTokenizer

from .engine.engine import Engine
from .engine.model_runner import ModelRunner
from .engine.request import FinishReason


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")


class _Output(TypedDict):
    text: str
    token_ids: list[int]
    finish_reason: FinishReason | None


class LLM:
    def __init__(self, model_path: str, *, speculate: bool = True) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._engine = Engine(ModelRunner.from_pretrained(model_path), speculate=speculate)

    def generate(self, prompts: Sequence[str], sampling_params: SamplingParams) -> list[_Output]:
        if isinstance(prompts, str):
            raise TypeError("prompts must be a sequence of strings")

        prompt_ids = [self._tokenizer.encode(prompt) for prompt in prompts]
        if any(not tokens for tokens in prompt_ids):
            raise ValueError("prompts must encode to at least one token")

        requests = [
            self._engine.submit(
                str(index), tokens, sampling_params.max_new_tokens,
                ignore_eos=sampling_params.ignore_eos,
            )
            for index, tokens in enumerate(prompt_ids)
        ]
        while self._engine.busy():
            self._engine.tick()

        return [
            {
                "text": self._tokenizer.decode(request.generated_ids, skip_special_tokens=True),
                "token_ids": request.generated_ids,
                "finish_reason": request.finish_reason,
            }
            for request in requests
        ]
