"""Greedy offline batch execution."""

import torch

from .model_runner import ModelRunner
from .request import Request
from .scheduler import Scheduler


class Engine:
    def __init__(self, runner: ModelRunner) -> None:
        self.runner = runner
        self.scheduler = Scheduler()

    def submit(
        self, name: str, prompt_ids: list[int], max_new_tokens: int, *, ignore_eos: bool = False,
    ) -> Request:
        if not prompt_ids or max_new_tokens < 1:
            raise ValueError("submit requires a prompt and a positive output length")

        eos_token_ids = self.runner.eos_token_ids
        if ignore_eos:
            eos_token_ids = ()

        request = Request(name, prompt_ids, max_new_tokens, eos_token_ids=eos_token_ids)
        self.scheduler.enqueue(request)
        return request

    def busy(self) -> bool:
        return self.scheduler.busy

    @torch.inference_mode()
    def tick(self) -> list[Request]:
        """Return the batch that ran this tick, including requests that finished."""
        batch, needs_prefill = self.scheduler.schedule_batch()
        if not batch:
            return []

        if needs_prefill:
            prompts: list[list[int]] = []
            max_new_tokens = 0
            for request in batch:
                prompts.append(request.prompt_ids)
                max_new_tokens = max(max_new_tokens, request.max_new_tokens)

            first_tokens = self.runner.run_prefill(prompts, max_new_tokens)
            generated = [[token_id] for token_id in first_tokens]
        else:
            generated = self.decode(batch)

        surviving_rows = self.scheduler.complete_step(generated)
        if surviving_rows is not None:
            self.runner.keep_rows(surviving_rows)

        return batch

    def decode(self, batch: list[Request]) -> list[list[int]]:
        input_tokens: list[list[int]] = []
        for request in batch:
            last_generated_token = request.generated_ids[-1]
            input_tokens.append([last_generated_token])

        return self.runner.run_decode(input_tokens)
