"""Preallocated KV storage and attention mask for one batch."""

from typing import cast

import torch
from torch.nn.functional import pad
from transformers.cache_utils import Cache, DynamicLayer


class _CacheLayer(DynamicLayer):
    def __init__(self, capacity: int) -> None:
        super().__init__()
        self.capacity = capacity
        self.length = 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        shape = (*key_states.shape[:-2], self.capacity, key_states.size(-1))
        self.keys = key_states.new_empty(shape)
        self.values = value_states.new_empty(shape)
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        assert self.keys is not None and self.values is not None
        
        end = self.length + key_states.size(-2)
        self.keys[..., self.length:end, :].copy_(key_states)
        self.values[..., self.length:end, :].copy_(value_states)
        self.length = end
        
        return self.keys[..., :end, :], self.values[..., :end, :]

    def get_seq_length(self) -> int:
        return self.length

    def crop(self, tokens_to_remove: int) -> None:
        self.length += tokens_to_remove


class KVCache(Cache):
    def __init__(self, num_layers: int, capacity: int, mask: torch.Tensor) -> None:
        super().__init__(layers=[_CacheLayer(capacity) for _ in range(num_layers)])
        self._mask = mask

    @property
    def attention_mask(self) -> torch.Tensor:
        return self._mask

    def prepare_decode(self, width: int) -> torch.Tensor:
        """Extend the mask and return positions for the incoming decode tokens."""
        positions = self._mask.sum(dim=1, keepdim=True) + torch.arange(width)
        self._mask = pad(self._mask, (0, width), value=True)
        return positions

    def rollback(self, rejected: int) -> None:
        self.crop(-rejected)
        self._mask = self._mask[:, :-rejected]

    def keep_rows(self, rows: list[int]) -> None:
        indices = torch.tensor(rows)
        self.batch_select_indices(indices)
        self._mask = self._mask.index_select(0, indices)

    def snapshot_prefix(self, start: int, length: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        end = start + length
        saved = []
        
        for cache_layer in self.layers:
            layer = cast(_CacheLayer, cache_layer)
            assert layer.keys is not None and layer.values is not None
            keys = layer.keys[:1, :, start:end, :].clone()
            values = layer.values[:1, :, start:end, :].clone()
            saved.append((keys, values))
            
        return saved

    def seed_prefix(
        self, layers: list[tuple[torch.Tensor, torch.Tensor]], length: int, batch_size: int,
    ) -> None:
        for layer_idx, (keys, values) in enumerate(layers):
            self.update(
                keys[..., :length, :].expand(batch_size, -1, -1, -1),
                values[..., :length, :].expand(batch_size, -1, -1, -1),
                layer_idx,
            )
