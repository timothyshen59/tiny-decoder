"""A bounded prompt prefix reusable across offline batches."""

from dataclasses import dataclass

from torch import Tensor

MAX_PREFIX_TOKENS = 256


@dataclass(frozen=True)
class Prefix:
    tokens: list[int]
    layers: list[tuple[Tensor, Tensor]]

    def match(self, prompts: list[list[int]]) -> int:
        length = len(self.tokens)
        
        for prompt in prompts:
            length = min(length, len(prompt) - 1)
            for index in range(length):
                if prompt[index] != self.tokens[index]:
                    length = index
                    break
            if length == 0:
                return 0
        return length
