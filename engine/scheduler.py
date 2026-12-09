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

    def next_batch(self) -> tuple[list[Request], bool]:
        """Return the requests in cache row order and whether they need prefill."""
        if self._active:
            return self._active, False

        self._active, self._pending = self._pending, []
        return self._active, True

    def complete_step(self, generated: list[list[int]]) -> list[int] | None:
        """Return the surviving cache rows if any request finished."""
        keep_rows = []
        for row, (request, tokens) in enumerate(zip(self._active, generated, strict=True)):
            request.append(tokens)
            if request.finish_reason is None:
                keep_rows.append(row)

        if len(keep_rows) == len(self._active):
            return None

        self._active = [self._active[row] for row in keep_rows]
        
        return keep_rows
