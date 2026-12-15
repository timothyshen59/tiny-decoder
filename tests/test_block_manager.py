import pytest

from engine.core.block_manager import Block, BlockManager


def test_reserve_allocates_only_new_pages_and_tracks_peak_usage():
    manager = BlockManager(block_size=4, num_blocks=4)

    manager.reserve_for_lengths([1, 5])
    first_tables = [row.copy() for row in manager.tables]

    manager.reserve_for_lengths([4, 8])

    assert manager.tables == [[first_tables[0][0]], first_tables[1]]
    assert manager.peak_blocks == 3
    assert [block.ref_count for block in manager.blocks] == [1, 1, 1, 0]


def test_reserve_failure_leaves_tables_and_free_pool_unchanged():
    manager = BlockManager(block_size=2, num_blocks=2)
    manager.reserve_for_lengths([1, 1])
    tables = [row.copy() for row in manager.tables]
    free = manager.free.copy()

    with pytest.raises(MemoryError):
        manager.reserve_for_lengths([3, 3])

    assert manager.tables == tables
    assert manager.free == free


def test_truncate_releases_pages_for_reuse():
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([5])
    retained = manager.tables[0][0]

    manager.truncate([2])
    reusable = next(reversed(manager.free))
    manager.reserve_for_lengths([4])

    assert manager.tables[0] == [retained, reusable]
    assert manager.blocks[reusable].ref_count == 1


def test_keep_rows_releases_removed_rows_and_preserves_requested_order():
    manager = BlockManager(block_size=2, num_blocks=5)
    manager.reserve_for_lengths([3, 1, 3])
    kept = [manager.tables[2], manager.tables[0]]
    removed = manager.tables[1][0]

    manager.keep_rows([2, 0])

    assert manager.tables == kept
    assert manager.blocks[removed].ref_count == 0
    assert manager.blocks[removed].block_id in manager.free


def test_empty_keep_rows_releases_every_block_and_allows_new_rows():
    manager = BlockManager(block_size=2, num_blocks=2)
    manager.reserve_for_lengths([3])

    manager.keep_rows([])
    manager.reserve_for_lengths([2])

    assert len(manager.tables) == 1
    assert len(manager.tables[0]) == 1
    assert all(block.ref_count == 0 for block in manager.blocks if block.block_id in manager.free)


@pytest.mark.parametrize("lengths", [[-1], [1, -1]])
def test_reserve_rejects_negative_lengths_without_mutating_state(lengths):
    manager = BlockManager(block_size=2, num_blocks=2)
    tables = [row.copy() for row in manager.tables]
    free = manager.free.copy()

    with pytest.raises(ValueError):
        manager.reserve_for_lengths(lengths)

    assert manager.tables == tables
    assert manager.free == free


def test_reserve_rejects_row_count_changes_without_mutating_state():
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([1, 2])
    tables = [row.copy() for row in manager.tables]

    with pytest.raises(ValueError):
        manager.reserve_for_lengths([1])

    assert manager.tables == tables


@pytest.mark.parametrize("lengths", [[-1], [5], [1, 1]])
def test_truncate_rejects_invalid_lengths_without_mutating_state(lengths):
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([3])
    tables = [row.copy() for row in manager.tables]
    free = manager.free.copy()

    with pytest.raises(ValueError):
        manager.truncate(lengths)

    assert manager.tables == tables
    assert manager.free == free


@pytest.mark.parametrize("rows", [[1], [-1], [0, 0]])
def test_keep_rows_rejects_invalid_rows_without_mutating_state(rows):
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([1])
    tables = [row.copy() for row in manager.tables]
    free = manager.free.copy()

    with pytest.raises(ValueError):
        manager.keep_rows(rows)

    assert manager.tables == tables
    assert manager.free == free


def test_block_has_only_identity_reference_count_and_hash():
    assert Block.__dataclass_fields__.keys() == {"block_id", "ref_count", "hash"}


def test_cached_prefix_is_shared_until_recycled():
    manager = BlockManager(block_size=2, num_blocks=4)
    prompts = [[1, 2, 3], [1, 2, 4]]
    assert manager.reserve_prefill(prompts) == [0, 0]
    for prompt, table in zip(prompts, manager.tables, strict=True):
        manager.cache_prefix_blocks(prompt, table, len(prompt))
    shared_id = manager.tables[0][0]
    assert manager.tables[1][0] == shared_id
    assert manager.blocks[shared_id].ref_count == 2
    manager.keep_rows([])
    assert manager.blocks[shared_id].ref_count == 0
    assert manager.reserve_prefill(prompts) == [2, 2]
    assert [table[0] for table in manager.tables] == [shared_id, shared_id]

    manager.keep_rows([])
    manager.reserve_prefill([[9] * 8])
    assert manager.blocks[shared_id].hash == -1
    manager.keep_rows([])
    assert manager.reserve_prefill(prompts) == [0, 0]


def test_prefill_reserves_later_prefix_hits_before_recycling_pages():
    manager = BlockManager(block_size=2, num_blocks=4)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    manager.reserve_prefill(prompts)
    for prompt, table in zip(prompts, manager.tables, strict=True):
        manager.cache_prefix_blocks(prompt, table, len(prompt))
    hit_id = manager.tables[0][0]
    manager.keep_rows([])

    assert manager.reserve_prefill([[9, 10, 11, 12], [1, 2, 13]]) == [0, 2]
    assert manager.tables[1][0] == hit_id
    assert manager.blocks[hit_id].ref_count == 1
    assert all(block.hash == -1 for block in manager.blocks if block.block_id != hit_id)


def test_truncate_rejects_partial_cached_page_before_releasing_any_blocks():
    manager = BlockManager(block_size=2, num_blocks=5)
    prompts = [[1, 2, 3], [1, 2, 4]]
    manager.reserve_prefill(prompts)
    for prompt, table in zip(prompts, manager.tables, strict=True):
        manager.cache_prefix_blocks(prompt, table, len(prompt))
    tables = [table.copy() for table in manager.tables]
    free = manager.free.copy()
    with pytest.raises(ValueError, match="cannot truncate within a cached prefix block"):
        manager.truncate([2, 1])

    assert manager.tables == tables
    assert manager.free == free
    assert manager.blocks[tables[0][0]].ref_count == 2


def test_cache_prefix_blocks_indexes_only_populated_full_pages():
    manager = BlockManager(block_size=2, num_blocks=4)
    tokens = [1, 2, 3, 4, 5]
    manager.reserve_prefill([tokens])
    table = manager.tables[0]
    manager.cache_prefix_blocks(tokens, table, up_to_len=3)
    first_hash = manager.blocks[table[0]].hash
    assert first_hash != -1
    assert [manager.blocks[block_id].hash for block_id in table[1:]] == [-1, -1]

    manager.cache_prefix_blocks(tokens, table, up_to_len=5)
    assert manager.blocks[table[0]].hash == first_hash
    assert manager.blocks[table[1]].hash != -1
    assert manager.blocks[table[2]].hash == -1

    manager.keep_rows([])
    assert manager.reserve_prefill([tokens]) == [4]
