"""Verify one linear draft per request on the paged engine."""

from ..core.engine import Engine
from ..core.model_runner import ModelRunner
from ..core.request import Request
from .draft import MAX_LOOKAHEAD, draft_batch
from .verifier import verified_width


class SpeculativeDecoder(Engine):
    def __init__(self, runner: ModelRunner, lookahead: int = MAX_LOOKAHEAD) -> None:
        if not 1 <= lookahead <= MAX_LOOKAHEAD:
            raise ValueError(f"lookahead must be between 1 and {MAX_LOOKAHEAD}")
        super().__init__(runner)
        self.lookahead = lookahead

    def decode(self, batch: list[Request]) -> list[list[int]]:
        drafts = draft_batch(batch, self.lookahead)
        if not drafts:
            return super().decode(batch)

        inputs = [
            [request.generated_ids[-1], *draft]
            for request, draft in zip(batch, drafts, strict=True)
        ]
        try:
            generated = self.runner.run_decode(inputs)
        except MemoryError:
            return super().decode(batch)
        accepted = verified_width(generated, drafts)
        rejected = len(inputs[0]) - accepted
        if rejected:
            self.runner.rollback(rejected)
        return [row[:accepted] for row in generated]
