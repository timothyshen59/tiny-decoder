"""Triton page writes and online-softmax attention for CUDA tensors."""

import torch
import triton
import triton.language as tl

from ..paged_attention import PageBatch


@triton.jit
def _write_pages_kernel(
    key_states,
    value_states,
    key_pool,
    value_pool,
    slots,
    rows: tl.constexpr,
    heads: tl.constexpr,
    width: tl.constexpr,
    dim: tl.constexpr,
    block_size: tl.constexpr,
    key_row_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    key_token_stride: tl.constexpr,
    value_row_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    value_token_stride: tl.constexpr,
    pool_page_stride: tl.constexpr,
    pool_head_stride: tl.constexpr,
    pool_token_stride: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token_index = tl.program_id(0)
    head = tl.program_id(1)
    row = token_index // width
    token = token_index % width
    slot = tl.load(slots + token_index)
    if slot >= 0:
        page = slot // block_size
        offset = slot % block_size
        dim_offsets = tl.arange(0, BLOCK_D)
        mask = dim_offsets < dim
        key = tl.load(
            key_states + row * key_row_stride + head * key_head_stride + token * key_token_stride + dim_offsets,
            mask=mask,
            other=0.0,
        )
        value = tl.load(
            value_states + row * value_row_stride + head * value_head_stride + token * value_token_stride + dim_offsets,
            mask=mask,
            other=0.0,
        )
        key_offset = page * pool_page_stride + head * pool_head_stride + offset * pool_token_stride + dim_offsets
        tl.store(key_pool + key_offset, key, mask=mask)
        tl.store(value_pool + key_offset, value, mask=mask)


@triton.jit
def _attend_pages_kernel(
    query,
    key_pool,
    value_pool,
    table,
    lengths,
    cu_seqlens,
    output,
    total_queries: tl.constexpr,
    batch_rows: tl.constexpr,
    query_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    query_width: tl.constexpr,
    table_width: tl.constexpr,
    dim: tl.constexpr,
    block_size: tl.constexpr,
    scale: tl.constexpr,
    window: tl.constexpr,
    packed: tl.constexpr,
    query_row_stride: tl.constexpr,
    query_head_stride: tl.constexpr,
    query_token_stride: tl.constexpr,
    key_page_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    key_token_stride: tl.constexpr,
    value_page_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    value_token_stride: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    query_head_index = tl.program_id(0)
    query_index = query_head_index // query_heads
    query_head = query_head_index % query_heads
    if query_index < total_queries:
        if packed:
            sequence = 0
            for candidate in range(batch_rows):
                row_start = tl.load(cu_seqlens + candidate)
                row_end = tl.load(cu_seqlens + candidate + 1)
                if query_index >= row_start and query_index < row_end:
                    sequence = candidate
            query_row = 0
            query_token = query_index
            query_position = query_index - tl.load(cu_seqlens + sequence)
        else:
            query_row = query_index // query_width
            query_token = query_index % query_width
            sequence = query_row
            query_position = query_token

        context_length = tl.maximum(tl.load(lengths + sequence) + query_position + 1, 0)
        first_token = 0
        if window > 0:
            first_token = tl.maximum(0, context_length - window)

        kv_head = query_head // (query_heads // kv_heads)
        dim_offsets = tl.arange(0, BLOCK_D)
        query_values = tl.load(
            query + query_row * query_row_stride + query_head * query_head_stride + query_token * query_token_stride + dim_offsets,
            mask=dim_offsets < dim,
            other=0.0,
        ).to(tl.float32)
        maximum = float("-inf")
        denominator = 0.0
        accumulator = tl.full((BLOCK_D,), 0.0, dtype=tl.float32)

        for block_start in range(first_token, context_length, BLOCK_N):
            token_offsets = block_start + tl.arange(0, BLOCK_N)
            page_offsets = token_offsets // block_size
            block_ids = tl.load(table + sequence * table_width + page_offsets, mask=token_offsets < context_length, other=-1)
            within_page = token_offsets % block_size
            key_offsets = (
                block_ids[:, None] * key_page_stride
                + kv_head * key_head_stride
                + within_page[:, None] * key_token_stride
                + dim_offsets[None, :]
            )
            token_mask = (token_offsets < context_length) & (block_ids >= 0)
            keys = tl.load(
                key_pool + key_offsets,
                mask=token_mask[:, None] & (dim_offsets[None, :] < dim),
                other=0.0,
            ).to(tl.float32)
            values = tl.load(
                value_pool + block_ids[:, None] * value_page_stride
                + kv_head * value_head_stride
                + within_page[:, None] * value_token_stride
                + dim_offsets[None, :],
                mask=token_mask[:, None] & (dim_offsets[None, :] < dim),
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(keys * query_values[None, :], axis=1) * scale
            scores = tl.where(token_mask, scores, float("-inf"))
            tile_maximum = tl.max(scores, axis=0)
            next_maximum = tl.maximum(maximum, tile_maximum)
            old_scale = tl.exp(maximum - next_maximum)
            probabilities = tl.exp(scores - next_maximum)
            denominator = denominator * old_scale + tl.sum(probabilities, axis=0)
            accumulator = accumulator * old_scale + tl.sum(probabilities[:, None] * values, axis=0)
            maximum = next_maximum

        result = accumulator / tl.maximum(denominator, 1.0e-20)
        output_index = query_row * query_heads * query_width * dim + query_head * query_width * dim + query_token * dim + dim_offsets
        tl.store(output + output_index, result, mask=dim_offsets < dim)


def write_pages(
    batch: PageBatch,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    key_pool: torch.Tensor,
    value_pool: torch.Tensor,
) -> None:
    rows, heads, width, dim = key_states.shape
    if (
        value_states.shape != key_states.shape
        or (rows, width) != tuple(batch.slots.shape)
        or (heads, dim) != (key_pool.size(1), key_pool.size(-1))
        or key_pool.shape != value_pool.shape
    ):
        raise ValueError("projections do not match their KV pages")
    _write_pages_kernel[(rows * width, heads)](
        key_states,
        value_states,
        key_pool,
        value_pool,
        batch.slots,
        rows,
        heads,
        width,
        dim,
        batch.block_size,
        *key_states.stride()[:3],
        *value_states.stride()[:3],
        key_pool.stride(0),
        key_pool.stride(1),
        key_pool.stride(2),
        triton.next_power_of_2(dim),
    )


def attend_pages(
    batch: PageBatch,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    scale: float,
    *,
    window: int = 0,
) -> torch.Tensor:
    rows, heads, width, dim = query.shape
    kv_heads = keys.size(1)
    if (
        (rows, width) != tuple(batch.slots.shape)
        or heads % kv_heads
        or dim != keys.size(-1)
        or batch.table.numel() == 0
        or values.shape != keys.shape
    ):
        raise ValueError("queries do not match their KV pages")

    packed = batch.cu_seqlens.numel() > 0
    total_queries = width if packed else rows * width
    output = torch.empty_like(query, memory_format=torch.contiguous_format)
    _attend_pages_kernel[(total_queries * heads,)](
        query,
        keys,
        values,
        batch.table,
        batch.lengths,
        batch.cu_seqlens,
        output,
        total_queries,
        batch.cu_seqlens.numel() - 1 if packed else rows,
        heads,
        kv_heads,
        width,
        batch.table.size(1),
        dim,
        batch.block_size,
        scale,
        window,
        packed,
        *query.stride()[:3],
        keys.stride(0),
        keys.stride(1),
        keys.stride(2),
        values.stride(0),
        values.stride(1),
        values.stride(2),
        triton.next_power_of_2(dim),
        16,
        num_warps=4,
    )
    return output
