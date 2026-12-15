"""Interleave INT8 weights for the M-series CPU dot-product kernel."""

import ctypes
import platform
import subprocess
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..layers.linear import DecodeLinear
from .neon import Matmul


def pack_weights(weights: torch.Tensor) -> torch.Tensor:
    outer, inner = weights.shape
    if outer % 4 or inner % 16:
        raise ValueError("packed projections require four output columns and 16 input columns per tile")
    return weights.view(outer // 4, 4, inner // 4, 4).transpose(1, 2).contiguous()


@cache
def load_packed_matmul() -> Matmul:
    source = Path(__file__).with_name("csrc") / "packed_linear.c"
    with TemporaryDirectory() as directory:
        binary = Path(directory) / "packed_linear.dylib"
        subprocess.run(
            ["clang", "-O3", "-Wall", "-Wextra", "-Werror", "-march=armv8.2-a+dotprod",
             "-dynamiclib", str(source), "-o", str(binary)],
            check=True,
        )
        native = ctypes.CDLL(str(binary)).packed_linear

    native.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    native.restype = ctypes.c_int

    def matmul(input: torch.Tensor, weights: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        rows, inner = input.shape
        outer = scales.numel()
        input = input.contiguous()
        output = input.new_empty((rows, outer))
        jobs = min(torch.get_num_threads(), (outer + 127) // 128)
        if not native(input.data_ptr(), weights.data_ptr(), scales.data_ptr(), output.data_ptr(),
                      rows, inner, outer, jobs):
            raise MemoryError("could not allocate packed projection workspace")
        return output

    return matmul


def install_packed_weights(linears: Iterable[DecodeLinear]) -> None:
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        return
    matmul = load_packed_matmul()
    for linear in linears:
        outer, inner = linear.packed.shape
        if outer % 4 == 0 and inner % 16 == 0:
            linear.packed = pack_weights(linear.packed)
            linear.matmul = matmul
