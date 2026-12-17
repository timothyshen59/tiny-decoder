"""Select the execution backend during model-runner construction."""

import torch

from ..kernels.neon import Matmul
from .base import ExecutionBackend
from .cpu import cpu_backend


def create_backend(
    device: torch.device | str,
    *,
    matmul: Matmul | None = None,
    use_cuda_graphs: bool = True,
) -> ExecutionBackend:
    device = torch.device(device)
    if device.type == "cpu":
        return cpu_backend(matmul)
    if device.type == "cuda":
        from .cuda import CudaBackend

        return CudaBackend(device, use_cuda_graphs=use_cuda_graphs)
    raise ValueError(f"unsupported execution device: {device.type}")
