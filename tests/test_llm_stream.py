"""Tests for public token streaming."""

from typing import Any

from engine.llm import LLM, SamplingParams


class _Tokenizer:
    def encode(self, prompt: str) -> list[int]:
        assert prompt == "prompt"
        return [9]

    def decode(self, token_ids: list[int], **kwargs: Any) -> str:
        decoded = {
            (1,): "Hello",
            (1, 2): "Hello ",
            (1, 2, 3): "Hello world",
        }
        return decoded[tuple(token_ids)]


class _Request:
    def __init__(self) -> None:
        self.generated_ids: list[int] = []


class _Engine:
    def __init__(self) -> None:
        self.request = _Request()
        self.tokens = [1, 2, 3]
        self.step = 0
        self.submission: tuple[str, list[int], int, bool] | None = None

    def submit(
        self,
        name: str,
        prompt_ids: list[int],
        max_new_tokens: int,
        *,
        ignore_eos: bool,
    ) -> _Request:
        self.submission = (name, prompt_ids, max_new_tokens, ignore_eos)
        return self.request

    def busy(self) -> bool:
        return self.step < len(self.tokens)

    def tick(self) -> list[_Request]:
        self.request.generated_ids.append(self.tokens[self.step])
        self.step += 1
        return [self.request]


def test_stream_yields_decoded_chunks() -> None:
    llm: Any = LLM.__new__(LLM)
    llm._tokenizer = _Tokenizer()
    llm._engine = _Engine()

    text_chunks = list(llm.stream("prompt", SamplingParams(max_new_tokens=3)))

    assert "".join(text_chunks) == "Hello world"
    assert llm._engine.submission == ("stream", [9], 3, False)
