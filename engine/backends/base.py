"""Execution contract consumed by the shared model runner."""

from collections.abc import Callable
from typing import Any, Protocol

import torch

from ..core.kv_cache import KVCache

ModelForward = Callable[[torch.Tensor, torch.Tensor, int | torch.Tensor], torch.Tensor]


class ExecutionBackend(Protocol):
    device: torch.device

    def prepare_model(self, model: Any, layers: Any) -> list[Any]: ...

    def run_decode(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache: KVCache,
        forward: ModelForward,
    ) -> torch.Tensor: ...
