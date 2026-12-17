"""Load the native PyTorch operators for paged CPU attention."""

import platform
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import gettempdir

import torch
from torch.utils.cpp_extension import load


@dataclass(frozen=True)
class PageBatch:
    slots: torch.Tensor
    table: torch.Tensor
    lengths: torch.Tensor
    cu_seqlens: torch.Tensor
    block_size: int

    @classmethod
    def from_ranges(
        cls,
        tables: list[list[int]],
        starts: list[int],
        ends: list[int],
        block_size: int,
        *,
        packed: bool = False,
    ) -> "PageBatch":
        if block_size < 1 or not (len(tables) == len(starts) == len(ends)):
            raise ValueError("slot packing requires matching rows and a positive block size")
        table_width = max(map(len, tables), default=0)
        table = torch.tensor(
            [row + [-1] * (table_width - len(row)) for row in tables],
            dtype=torch.int32,
        ).reshape(len(tables), table_width)
        lengths = torch.tensor(starts, dtype=torch.int32)
        _load()
        slots, boundaries = torch.ops.test_engine.pack_kv_slots(
            table, lengths, ends, block_size, packed,
        )
        return cls(slots, table, lengths, boundaries, block_size)

    def to(self, device: torch.device) -> "PageBatch":
        return PageBatch(
            self.slots.to(device),
            self.table.to(device),
            self.lengths.to(device),
            self.cu_seqlens.to(device),
            self.block_size,
        )


@cache
def _load() -> None:
    source = Path(__file__).with_name("csrc") / "paged_attention.cpp"
    build_directory = Path(gettempdir()) / "mini_engine_torch_extensions" / f"torch-{torch.__version__}"
    build_directory.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-std=c++20"]
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        flags.append("-march=armv8.2-a+dotprod")
    load(
        name="test_engine_paged_attention",
        sources=[str(source)],
        extra_cflags=flags,
        build_directory=str(build_directory),
        verbose=False,
        is_python_module=False,
    )


def _cpu_float_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu" or tensor.dtype != torch.float32 or tensor.ndim != 4:
        raise ValueError("paged attention requires four-dimensional FP32 CPU tensors")
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def write_pages(
    batch: PageBatch,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_pool: torch.Tensor,
    value_pool: torch.Tensor,
) -> None:
    if keys.device.type == "cuda":
        from .cuda.paged_attention import write_pages as write_cuda_pages

        write_cuda_pages(batch, keys, values, key_pool, value_pool)
        return

    keys, values = _cpu_float_tensor(keys), _cpu_float_tensor(values)
    rows, heads, width, dim = keys.shape
    if (
        values.shape != keys.shape
        or (rows, width) != tuple(batch.slots.shape)
        or (heads, dim) != (key_pool.size(1), key_pool.size(-1))
    ):
        raise ValueError("projections do not match their KV pages")
    _load()
    torch.ops.test_engine.write_paged_kv(
        keys, values, key_pool, value_pool, batch.slots, batch.block_size,
    )


def attend_pages(
    batch: PageBatch,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    scale: float,
    *,
    share_gqa_tiles: bool = False,
    window: int = 0,
) -> torch.Tensor:
    if query.device.type == "cuda":
        from .cuda.paged_attention import attend_pages as attend_cuda_pages

        return attend_cuda_pages(batch, query, keys, values, scale, window=window)

    query = _cpu_float_tensor(query)
    rows, heads, width, dim = query.shape
    kv_heads = keys.size(1)
    if (
        (rows, width) != tuple(batch.slots.shape)
        or heads % kv_heads
        or dim != keys.size(-1)
        or batch.table.numel() == 0
    ):
        raise ValueError("queries do not match their KV pages")
    _load()
    return torch.ops.test_engine.paged_attention(
        query,
        keys,
        values,
        batch.table,
        batch.lengths,
        batch.cu_seqlens,
        batch.block_size,
        scale,
        share_gqa_tiles,
        window,
    )
