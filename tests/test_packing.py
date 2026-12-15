import pytest
import torch

from engine.kernels.paged_attention import PageBatch


def test_pack_slots_flattens_ragged_logical_positions():
    batch = PageBatch.from_ranges([[7, 2], [4]], [1, 0], [3, 1], 2, packed=True)

    torch.testing.assert_close(batch.slots, torch.tensor([[15, 4, 8]], dtype=torch.int32))
    torch.testing.assert_close(batch.cu_seqlens, torch.tensor([0, 2, 3], dtype=torch.int32))


def test_pack_slots_rejects_ranges_without_allocated_blocks():
    with pytest.raises(RuntimeError, match="exceeds its request block table"):
        PageBatch.from_ranges([[3], [7, 2]], [0, 0], [3, 1], 2, packed=True)


@pytest.mark.parametrize("width", [1, 3])
def test_pack_slots_keeps_decode_rows_separate_across_page_boundaries(width):
    tables = [[7, 2, 6], [4, 1, 3]]
    starts = [1, 3]
    ends = [start + width for start in starts]
    batch = PageBatch.from_ranges(tables, starts, ends, block_size=2)
    expected = torch.tensor([
        [table[pos // 2] * 2 + pos % 2 for pos in range(start, end)]
        for table, start, end in zip(tables, starts, ends, strict=True)
    ], dtype=torch.int32)
    torch.testing.assert_close(batch.slots, expected)
    assert batch.cu_seqlens.numel() == 0
