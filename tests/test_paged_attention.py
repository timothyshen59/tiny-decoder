"""Compare native paged attention with dense causal attention."""

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from engine.core.kv_cache import KVCache


@pytest.mark.parametrize("window", [0, 1, 3])
def test_native_attention_reads_the_current_causal_window(window):
    cache = KVCache(num_layers=1, num_blocks=8, block_size=2, num_kv_heads=1, head_dim=8)
    rng = torch.Generator().manual_seed(23)
    keys = torch.randn((1, 1, 7, 8), generator=rng)
    values = torch.randn((1, 1, 7, 8), generator=rng)
    queries = torch.randn((1, 2, 7, 8), generator=rng)
    positions = torch.arange(7)
    distance = positions[:, None] - positions
    mask = distance >= 0
    if window:
        mask &= distance < window
    expected = scaled_dot_product_attention(
        queries, keys, values, attn_mask=mask, scale=0.25, enable_gqa=True,
    ).transpose(1, 2)

    cache.start_prefill([[1, 2, 3, 4, 5]])
    cache.update(keys[:, :, :5], values[:, :, :5], 0)
    prefill = cache.attend(0, queries[:, :, :5], 0.25, window=window)
    cache.finish_step([5])

    cache.start_decode(2)
    cache.update(keys[:, :, 5:], values[:, :, 5:], 0)
    decode = cache.attend(0, queries[:, :, 5:], 0.25, window=window)
    torch.testing.assert_close(torch.cat((prefill, decode), dim=1), expected, atol=2e-6, rtol=2e-6)
