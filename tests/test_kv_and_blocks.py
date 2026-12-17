"""Check fixed-capacity paged KV storage."""

import pytest
import torch
from transformers.cache_utils import DynamicLayer

from engine.core.kv_cache import KVCache


def test_cache_reuses_its_fixed_pool_and_rejects_exhaustion() -> None:
    cache = KVCache(num_layers=1, num_blocks=2, block_size=2, num_kv_heads=1, head_dim=4)
    layer = cache.layers[0]
    assert isinstance(layer, DynamicLayer) and layer.keys is not None
    pool_shape = layer.keys.shape
    cache.start_prefill([[1, 2, 3, 4]])
    cache.finish_step([4])
    assert cache.blocks.block_tables == [[0, 1]]

    with pytest.raises(MemoryError, match="KV block pool exhausted"):
        cache.start_decode()

    assert layer.keys.shape == pool_shape
    assert cache.blocks.block_tables == [[0, 1]]


def test_prefill_abort_releases_reserved_pages() -> None:
    cache = KVCache(num_layers=1, num_blocks=4, block_size=2, num_kv_heads=1, head_dim=4)
    cache.start_prefill([[1, 2, 3], [4, 5]])

    cache.abort_step()

    assert cache.blocks.block_tables == []
    assert cache.lengths == []
    cache.blocks.reserve_for_lengths([4, 4])
    assert sorted(block_id for table in cache.blocks.block_tables for block_id in table) == [0, 1, 2, 3]


def test_packed_prefill_attention_reads_each_request_from_its_pages() -> None:
    cache = KVCache(num_layers=1, num_blocks=4, block_size=2, num_kv_heads=1, head_dim=4)
    generator = torch.Generator().manual_seed(7)
    keys = torch.randn((1, 1, 5, 4), generator=generator)
    values = torch.randn((1, 1, 5, 4), generator=generator)
    query = torch.randn((1, 2, 5, 4), generator=generator)
    cache.start_prefill([[1, 2, 3], [4, 5]])
    cache.update(keys, values, 0)

    actual = cache.attend(0, query, 0.5)
    expected = torch.cat([
        torch.nn.functional.scaled_dot_product_attention(
            query[:, :, start:end], keys[:, :, start:end], values[:, :, start:end],
            is_causal=True, scale=0.5, enable_gqa=True,
        ).transpose(1, 2)
        for start, end in ((0, 3), (3, 5))
    ], dim=1)

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_decode_rollback_releases_only_rejected_pages() -> None:
    cache = KVCache(num_layers=1, num_blocks=8, block_size=2, num_kv_heads=1, head_dim=4)
    prompts = [[1, 2, 3], [1, 2, 4]]
    cache.start_prefill(prompts)
    prefix_kv = torch.zeros((1, 1, 6, 4))
    cache.update(prefix_kv, prefix_kv, 0)
    cache.finish_step([3, 3], prompts=prompts)
    original = [row.copy() for row in cache.blocks.block_tables]
    shared = cache.blocks.blocks[original[0][0]]
    prefix_hash = shared.hash

    cache.start_decode(4)
    draft_kv = torch.ones((2, 1, 4, 4))
    cache.update(draft_kv, draft_kv, 0)
    cache.finish_step([7, 7])
    released = [block_id for row in cache.blocks.block_tables for block_id in row[2:]]
    cache.rollback(3)

    assert cache.lengths == [4, 4]
    assert cache.blocks.block_tables == original
    assert shared.hash == prefix_hash and shared.ref_count == 2
    assert all(cache.blocks.blocks[block_id].ref_count == 0 for block_id in released)
    assert cache.start_decode().tolist() == [[4], [4]]
    cache.abort_step()
    assert cache.lengths == [4, 4]
    assert cache.blocks.block_tables == original
