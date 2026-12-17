"""CPU model and kernel setup."""

from typing import Any

import torch

from ..kernels.neon import Matmul, load_int8_matmul
from ..kernels.packed_linear import install_packed_weights
from ..layers.linear import DecodeLinear, install_decode_linears
from .base import ExecutionBackend, ModelForward


class CPUBackend:
    device = torch.device("cpu")

    def __init__(self, matmul: Matmul | None = None) -> None:
        self.matmul = matmul or load_int8_matmul()

    def prepare_model(self, model: Any, layers: Any) -> list[DecodeLinear]:
        linears = install_decode_linears(model, layers, self.matmul)
        install_packed_weights(linears)
        return linears

    def run_decode(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Any,
        forward: ModelForward,
    ) -> torch.Tensor:
        return forward(input_ids, position_ids, input_ids.size(1))


def cpu_backend(matmul: Matmul | None = None) -> ExecutionBackend:
    return CPUBackend(matmul)
