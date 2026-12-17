"""CUDA model setup and graph-backed decode."""

from typing import Any

import torch

from ..core.kv_cache import KVCache
from .base import ModelForward
from .cuda_decode import CudaDecodeExecutor


class CudaBackend:
    def __init__(self, device: torch.device, *, use_cuda_graphs: bool = True) -> None:
        if device.type != "cuda":
            raise ValueError("CUDABackend requires a CUDA device")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = device
        self._decode = CudaDecodeExecutor() if use_cuda_graphs else None

    def prepare_model(self, model: Any, layers: Any) -> list[Any]:
        model.to(self.device)
        return []

    def run_decode(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache: KVCache,
        forward: ModelForward,
    ) -> torch.Tensor:
        if self._decode is None:
            return forward(input_ids, position_ids, input_ids.size(1))
        return self._decode.run(input_ids, position_ids, cache, forward)
