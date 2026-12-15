"""Token state for one generation request."""

from dataclasses import dataclass, field
from typing import Literal

FinishReason = Literal["eos", "length"]


@dataclass
class Request:
    id: str
    prompt_ids: list[int]
    max_new_tokens: int
    generated_ids: list[int] = field(default_factory=list)
    eos_token_ids: tuple[int, ...] = ()
    finish_reason: FinishReason | None = field(default=None, init=False)

    @property
    def remaining_tokens(self) -> int:
        return self.max_new_tokens - len(self.generated_ids)

    def append_generated_tokens(self, tokens: list[int]) -> None:
        for token_id in tokens:
            self.generated_ids.append(token_id)
            if token_id in self.eos_token_ids:
                # A verified draft may contain more tokens after EOS.
                self.finish_reason = "eos"
                return

        if self.remaining_tokens == 0:
            self.finish_reason = "length"
