"""Load the Apple Silicon INT8 decode kernel."""

import ctypes
import platform
import subprocess
from collections.abc import Callable
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

Matmul = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@cache
def load_int8_matmul() -> Matmul:
    torch_matmul = torch.ops.aten._weight_int8pack_mm.default
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        return torch_matmul

    source = Path(__file__).with_name("csrc") / "int8_matmul.cpp"
    with TemporaryDirectory() as directory:
        binary = Path(directory) / "neon_linear.dylib"
        subprocess.run(
            ["clang++", "-O3", "-Wall", "-Wextra", "-Werror", "-march=armv8.2-a+dotprod",
             "-dynamiclib", str(source), "-o", str(binary)],
            check=True,
        )
        dot = ctypes.CDLL(str(binary)).neon_linear

    dot.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    dot.restype = ctypes.c_int

    def matmul(rows: torch.Tensor, weights: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        count, width = rows.shape
        outputs = weights.size(0)
        if width % 32:
            return torch_matmul(rows, weights, scales)

        rows = rows.contiguous()
        result = rows.new_empty((count, outputs))
        jobs = min(torch.get_num_threads(), (outputs + 127) // 128)
        success = dot(rows.data_ptr(), weights.data_ptr(), scales.data_ptr(), result.data_ptr(),
                      count, width, outputs, jobs)
        if not success:
            raise MemoryError("Could not allocate NEON activation workspace")
        return result

    return matmul
