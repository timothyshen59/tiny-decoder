"""Text generation API for the offline inference engine."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, TextStreamer

from .core.engine import Engine
from .core.model_runner import ModelRunner
from .core.request import FinishReason
from .speculative.decoder import SpeculativeDecoder
from .speculative.draft import MAX_LOOKAHEAD


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")


class LLM:
    def __init__(
        self,
        model_path: str,
        *,
        speculative_tokens: int = 0,
        device: str = "cpu",
    ) -> None:
        if not 0 <= speculative_tokens <= MAX_LOOKAHEAD:
            raise ValueError(f"speculative_tokens must be between 0 and {MAX_LOOKAHEAD}")

        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        runner = ModelRunner.from_pretrained(model_path, device=device)
        self._engine = (
            SpeculativeDecoder(runner, speculative_tokens)
            if speculative_tokens
            else Engine(runner)
        )

    def generate(
        self,
        prompts: Sequence[str],
        sampling_params: SamplingParams | None = None,
    ) -> list[dict[str, str | list[int] | FinishReason | None]]:
        if isinstance(prompts, str):
            raise TypeError("prompts must be a sequence of strings")

        params = sampling_params or SamplingParams()
        requests = []
        for index, prompt in enumerate(prompts):
            prompt_ids = self._tokenizer.encode(prompt)
            request = self._engine.submit(
                str(index),
                prompt_ids,
                params.max_new_tokens,
                ignore_eos=params.ignore_eos,
            )
            requests.append(request)

        while self._engine.busy():
            self._engine.tick()

        return [
            {
                "text": self._tokenizer.decode(req.generated_ids, skip_special_tokens=True),
                "token_ids": req.generated_ids,
                "finish_reason": req.finish_reason,
            }
            for req in requests
        ]

    def stream(
        self,
        prompt: str,
        sampling_params: SamplingParams | None = None,
    ) -> Iterator[str]:
        """Yield decoded text chunks as one request generates tokens."""
        params = sampling_params or SamplingParams()
        prompt_ids = self._tokenizer.encode(prompt)
        request = self._engine.submit(
            "stream",
            prompt_ids,
            params.max_new_tokens,
            ignore_eos=params.ignore_eos,
        )

        chunks: list[str] = []

        class TextCollector(TextStreamer):
            def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
                if text:
                    chunks.append(text)

        streamer = TextCollector(self._tokenizer, skip_special_tokens=True)
        seen = 0

        while self._engine.busy():
            self._engine.tick()
            new_tokens = request.generated_ids[seen:]
            if new_tokens:
                streamer.put(torch.tensor(new_tokens))
                seen = len(request.generated_ids)

            yield from chunks
            chunks.clear()

        streamer.end()
        yield from chunks
