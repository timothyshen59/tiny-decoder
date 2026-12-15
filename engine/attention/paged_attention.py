"""Transformers attention callbacks for the paged CPU cache."""

from contextvars import ContextVar
from typing import Any

import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import sdpa_mask

from ..core.kv_cache import KVCache
from ..layers.attention import _cpu_attention
from .sliding_window import attention_window

ATTENTION_IMPLEMENTATION = "test_engine_cpu_paged_runtime"
active_cache: ContextVar[KVCache | None] = ContextVar("active_paged_kv_cache", default=None)


def attention(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    cache = active_cache.get()
    if cache is None:
        return _cpu_attention(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if kwargs.get("softcap") is not None:
        raise ValueError("paged attention does not support attention logit softcapping")
    window = attention_window(module.config, module.layer_idx)
    return cache.attend(module.layer_idx, query, scaling, window=window), None


def attention_mask(*args: Any, **kwargs: Any) -> Any:
    return sdpa_mask(*args, **kwargs) if active_cache.get() is None else None


def register_paged_attention() -> None:
    AttentionInterface.register(ATTENTION_IMPLEMENTATION, attention)
    AttentionMaskInterface.register(ATTENTION_IMPLEMENTATION, attention_mask)
