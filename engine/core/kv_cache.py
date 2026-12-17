"""Fixed-capacity paged KV storage for one model runner."""

from typing import cast

import torch
from transformers.cache_utils import (
    Cache,
    CacheLayerMixin,
    DynamicLayer,
    LinearAttentionCacheLayerMixin,
)

from ..kernels.paged_attention import PageBatch, attend_pages, write_pages
from .block_manager import BlockManager


class _PageLayer(DynamicLayer):
    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        super().__init__()
        self.keys = keys
        self.values = values
        self.dtype = keys.dtype
        self.device = keys.device
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        batch: PageBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.keys is not None and self.values is not None
        write_pages(batch, key_states, value_states, self.keys, self.values)
        return key_states, value_states


class KVCache(Cache):
    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.blocks = BlockManager(block_size, num_blocks)
        pool_shape = (num_blocks, num_kv_heads, block_size, head_dim)
        layers: list[_PageLayer] = []
        for _ in range(num_layers):
            keys = torch.empty(pool_shape, dtype=torch.float32, device=self.device)
            values = torch.empty(pool_shape, dtype=torch.float32, device=self.device)
            layers.append(_PageLayer(keys, values))

        super().__init__(layers=cast(
            list[CacheLayerMixin | LinearAttentionCacheLayerMixin], layers,
        ))
        self.lengths: list[int] = []
        self._step: PageBatch | None = None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return max(self.lengths, default=0)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        key_length = self.get_seq_length(layer_idx) + query_length
        key_offset = 0
        return key_length, key_offset

    def start_prefill(self, prompts: list[list[int]]) -> list[int]:
        """Return the first uncached token position for each request."""
        assert self._step is None
        self.keep_rows([])
        cached_lengths = self.blocks.reserve_prefill(prompts)
        prompt_lengths = [len(prompt) for prompt in prompts]
        try:
            self._step = PageBatch.from_ranges(
                tables=self.blocks.block_tables,
                starts=cached_lengths,
                ends=prompt_lengths,
                block_size=self.blocks.block_size,
                packed=True,
            ).to(self.device)
        except Exception:
            self.blocks.remove_rows([])
            raise
        self.lengths = cached_lengths
        return cached_lengths

    def start_decode(self, width: int = 1) -> torch.Tensor:
        """Reserve KV slots and return position IDs shaped as (rows, width)."""
        assert self._step is None and width > 0
        committed_lengths = self.lengths
        target_lengths = [length + width for length in committed_lengths]
        self.blocks.reserve_for_lengths(target_lengths)
        try:
            position_ids = torch.tensor(committed_lengths, device=self.device).unsqueeze(1)
            if width > 1:
                token_offsets = torch.arange(width, device=self.device)
                position_ids = position_ids + token_offsets

            self._step = PageBatch.from_ranges(
                tables=self.blocks.block_tables,
                starts=committed_lengths,
                ends=target_lengths,
                block_size=self.blocks.block_size,
            ).to(self.device)
        except Exception:
            self.blocks.truncate(committed_lengths)
            raise
        return position_ids

    def set_step_batch(self, batch: PageBatch) -> None:
        assert self._step is not None
        self._step = batch

    @property
    def step_batch(self) -> PageBatch:
        assert self._step is not None
        return self._step

    def finish_step(self, lengths: list[int], *, prompts: list[list[int]] | None = None) -> None:
        assert self._step is not None
        if prompts is not None:
            # Full prompt blocks can be shared once every layer has written its KV.
            prompt_rows = zip(prompts, self.blocks.block_tables, lengths, strict=True)
            for prompt, block_table, length in prompt_rows:
                self.blocks.cache_prefix_blocks(prompt, block_table, length)

        self.lengths = list(lengths)
        self._step = None

    def abort_step(self) -> None:
        assert self._step is not None
        # Packed prefill owns a new batch. Decode can keep its previously committed lengths.
        if self._step.cu_seqlens.numel():
            self.keep_rows([])
        else:
            self.blocks.truncate(self.lengths)
        self._step = None

    def keep_rows(self, rows: list[int]) -> None:
        self.blocks.remove_rows(rows)
        surviving_lengths: list[int] = []
        for row in rows:
            surviving_lengths.append(self.lengths[row])
        self.lengths = surviving_lengths

    def rollback(self, rejected: int) -> None:
        assert self._step is None and rejected >= 0
        accepted_lengths = [length - rejected for length in self.lengths]
        self.blocks.truncate(accepted_lengths)
        self.lengths = accepted_lengths

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._step is not None
        layer = cast(_PageLayer, self.layers[layer_idx])
        return layer.update(key_states, value_states, self._step)

    def attend(
        self, layer_idx: int, query: torch.Tensor, scale: float, *, window: int = 0,
    ) -> torch.Tensor:
        assert self._step is not None
        layer = cast(_PageLayer, self.layers[layer_idx])
        assert layer.keys is not None and layer.values is not None
        return attend_pages(self._step, query, layer.keys, layer.values, scale, window=window)
