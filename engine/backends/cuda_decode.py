"""Capture and replay fixed-shape CUDA decode steps."""

from dataclasses import dataclass

import torch

from ..core.kv_cache import KVCache
from ..kernels.paged_attention import PageBatch
from .base import ModelForward

_BATCH_BUCKETS = (1, 2, 4, 8)


@dataclass
class _DecodeGraph:
    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    page_batch: PageBatch
    output: torch.Tensor


class CudaDecodeExecutor:
    def __init__(self) -> None:
        self._graphs: dict[tuple[int, int], _DecodeGraph] = {}

    def run(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache: KVCache,
        forward: ModelForward,
    ) -> torch.Tensor:
        active_rows, width = input_ids.shape
        dynamic_batch = cache.step_batch
        bucket = next((size for size in _BATCH_BUCKETS if active_rows <= size), None)
        if bucket is None:
            return forward(input_ids, position_ids, width)

        key = (bucket, width)
        decode_graph = self._graphs.get(key)
        if decode_graph is None:
            decode_graph = self._capture(key, input_ids, position_ids, cache, forward)
            self._graphs[key] = decode_graph

        self._copy_inputs(
            input_ids,
            position_ids,
            dynamic_batch,
            decode_graph.input_ids,
            decode_graph.position_ids,
            decode_graph.page_batch,
        )
        cache.set_step_batch(decode_graph.page_batch)
        decode_graph.graph.replay()
        return decode_graph.output[:active_rows]

    def _capture(
        self,
        key: tuple[int, int],
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cache: KVCache,
        forward: ModelForward,
    ) -> _DecodeGraph:
        batch_size, width = key
        device = input_ids.device
        input_buffer = torch.zeros((batch_size, width), dtype=input_ids.dtype, device=device)
        position_buffer = torch.zeros_like(input_buffer)
        page_batch = PageBatch(
            slots=torch.full((batch_size, width), -1, dtype=torch.int32, device=device),
            table=torch.full(
                (batch_size, len(cache.blocks.blocks)), -1, dtype=torch.int32, device=device,
            ),
            lengths=torch.full((batch_size,), -width, dtype=torch.int32, device=device),
            cu_seqlens=torch.empty((0,), dtype=torch.int32, device=device),
            block_size=cache.blocks.block_size,
        )
        self._copy_inputs(
            input_ids, position_ids, cache.step_batch,
            input_buffer, position_buffer, page_batch,
        )
        cache.set_step_batch(page_batch)

        current_stream = torch.cuda.current_stream(device)
        warmup_stream = torch.cuda.Stream(device=device)
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream), torch.inference_mode():
            for _ in range(3):
                forward(input_buffer, position_buffer, width)
        current_stream.wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(device), torch.inference_mode(), torch.cuda.graph(graph):
            output = forward(input_buffer, position_buffer, width)
        torch.cuda.synchronize(device)
        return _DecodeGraph(graph, input_buffer, position_buffer, page_batch, output)

    @staticmethod
    def _copy_inputs(
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        dynamic_batch: PageBatch,
        input_buffer: torch.Tensor,
        position_buffer: torch.Tensor,
        page_batch: PageBatch,
    ) -> None:
        active_rows, width = input_ids.shape
        input_buffer.zero_()
        position_buffer.zero_()
        input_buffer[:active_rows].copy_(input_ids)
        position_buffer[:active_rows].copy_(position_ids)

        page_batch.slots.fill_(-1)
        page_batch.table.fill_(-1)
        page_batch.lengths.fill_(-width)
        page_batch.slots[:active_rows].copy_(dynamic_batch.slots)
        table_width = dynamic_batch.table.size(1)
        page_batch.table[:active_rows, :table_width].copy_(dynamic_batch.table)
        page_batch.lengths[:active_rows].copy_(dynamic_batch.lengths)
