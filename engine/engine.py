"""Greedy offline batch execution with optional n-gram speculation."""

import torch

from . import speculation
from .model_runner import ModelRunner
from .request import Request
from .scheduler import Scheduler


class Engine:
    def __init__(self, runner: ModelRunner, *, speculate: bool = True) -> None:
        self.runner = runner
        self.speculate = speculate
        self.scheduler = Scheduler()

    def submit(
        self, name: str, prompt_ids: list[int], max_new_tokens: int, *, ignore_eos: bool = False,
    ) -> Request:
        if not prompt_ids or max_new_tokens < 1:
            raise ValueError("submit requires a prompt and a positive output length")
        
        eos_token_ids = () if ignore_eos else self.runner.eos_token_ids
        request = Request(name, prompt_ids, max_new_tokens, eos_token_ids=eos_token_ids)
        self.scheduler.enqueue(request)
        
        return request

    def busy(self) -> bool:
        return self.scheduler.busy

    @torch.inference_mode()
    def tick(self) -> list[Request]:
        batch, needs_prefill = self.scheduler.next_batch()
        
        if not batch:
            return []

        if needs_prefill:
            prompts = [request.prompt_ids for request in batch]
            max_new_tokens = max(request.max_new_tokens for request in batch)
            generated = [[token] for token in self.runner.run_prefill(prompts, max_new_tokens)]
            
        else:
            generated = self._decode(batch)

        keep_rows = self.scheduler.complete_step(generated)
        
        if keep_rows is not None:
            self.runner.keep_rows(keep_rows)
            
        return batch

    def _decode(self, batch: list[Request]) -> list[list[int]]:
        tokens = [[request.generated_ids[-1]] for request in batch]
        drafts = speculation.draft_batch(batch) if self.speculate else []
        
        if not drafts:
            return self.runner.run_decode(tokens)

        for row, draft in zip(tokens, drafts, strict=True):
            row.extend(draft)
            
        generated = self.runner.run_decode(tokens)
        accepted = speculation.verified_width(generated, drafts)
        rejected = len(tokens[0]) - accepted
        
        if rejected:
            self.runner.rollback(rejected)
            return [row[:accepted] for row in generated]
        return generated
