"""Batch admission and request retirement for offline generation."""

from .request import Request


class Scheduler:
    def __init__(self) -> None:
        self._pending: list[Request] = []
        self._active: list[Request] = []

    @property
    def busy(self) -> bool:
        return bool(self._active or self._pending)

    def enqueue(self, request: Request) -> None:
        self._pending.append(request)

    def schedule_batch(self) -> tuple[list[Request], bool]:
        """Return the requests in cache row order and whether they need prefill."""
        if self._active:
            return self._active, False

        self._active = self._pending
        self._pending = []
        return self._active, True

    def complete_step(self, generated: list[list[int]]) -> list[int] | None:
        """Return surviving row indices from before compaction, or None if every row survives."""
        surviving_rows: list[int] = []
        step_outputs = zip(self._active, generated, strict=True)
        for row, (request, tokens) in enumerate(step_outputs):
            request.append_generated_tokens(tokens)
            if request.finish_reason is None:
                surviving_rows.append(row)

        if len(surviving_rows) == len(self._active):
            return None

        surviving_requests: list[Request] = []
        for row in surviving_rows:
            surviving_requests.append(self._active[row])

        self._active = surviving_requests
        return surviving_rows
