import pytest

from engine.core.block_manager import Block, BlockManager


def assert_pool_invariants(manager: BlockManager) -> None:
    free_block_ids = set(manager.free_block_ids)
    active_block_ids = manager.used_block_ids
    all_block_ids = set(range(len(manager.blocks)))

    assert len(free_block_ids) == len(manager.free_block_ids)
    assert free_block_ids.isdisjoint(active_block_ids)
    assert free_block_ids | active_block_ids == all_block_ids
    assert active_block_ids == {
        block.block_id for block in manager.blocks if block.ref_count > 0
    }
    assert free_block_ids == {
        block.block_id for block in manager.blocks if block.ref_count == 0
    }


def test_reserve_allocates_only_new_pages_and_tracks_peak_usage():
    manager = BlockManager(block_size=4, num_blocks=4)

    manager.reserve_for_lengths([1, 5])
    first_tables = [row.copy() for row in manager.block_tables]

    manager.reserve_for_lengths([4, 8])

    assert manager.block_tables == [[first_tables[0][0]], first_tables[1]]
    assert manager.peak_blocks == 3
    assert [block.ref_count for block in manager.blocks] == [1, 1, 1, 0]
    assert manager.used_block_ids == {0, 1, 2}
    assert set(manager.free_block_ids) == {3}
    assert_pool_invariants(manager)


def test_reserve_failure_leaves_tables_and_free_pool_unchanged():
    manager = BlockManager(block_size=2, num_blocks=2)
    manager.reserve_for_lengths([1, 1])
    tables = [row.copy() for row in manager.block_tables]
    free = manager.free_block_ids.copy()

    with pytest.raises(MemoryError):
        manager.reserve_for_lengths([3, 3])

    assert manager.block_tables == tables
    assert manager.free_block_ids == free
    assert manager.used_block_ids == {0, 1}
    assert_pool_invariants(manager)


def test_block_allocation_and_reference_release_preserve_pool_invariants():
    manager = BlockManager(block_size=2, num_blocks=1)
    block_id = manager._allocate_block()

    assert manager.blocks[block_id].ref_count == 1
    assert_pool_invariants(manager)
    with pytest.raises(MemoryError, match="KV block pool exhausted"):
        manager._allocate_block()
    with pytest.raises(AssertionError):
        manager._deallocate_block(block_id)

    manager.acquire(block_id)
    manager.release(block_id)
    assert manager.blocks[block_id].ref_count == 1
    assert_pool_invariants(manager)

    manager.release(block_id)
    assert manager.blocks[block_id].ref_count == 0
    assert_pool_invariants(manager)
    with pytest.raises(AssertionError):
        manager.release(block_id)
    with pytest.raises(AssertionError):
        manager._deallocate_block(block_id)


def test_truncate_releases_pages_for_reuse():
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([5])
    retained = manager.block_tables[0][0]

    manager.truncate([2])
    reusable = manager.free_block_ids[0]
    manager.reserve_for_lengths([4])

    assert manager.block_tables[0] == [retained, reusable]
    assert manager.blocks[reusable].ref_count == 1
    assert_pool_invariants(manager)


def test_remove_rows_releases_removed_rows_and_preserves_requested_order():
    manager = BlockManager(block_size=2, num_blocks=5)
    manager.reserve_for_lengths([3, 1, 3])
    kept = [manager.block_tables[2], manager.block_tables[0]]
    removed = manager.block_tables[1][0]

    manager.remove_rows([2, 0])

    assert manager.block_tables == kept
    assert manager.blocks[removed].ref_count == 0
    assert manager.blocks[removed].block_id in manager.free_block_ids
    assert_pool_invariants(manager)


def test_empty_remove_rows_releases_every_block_and_allows_new_rows():
    manager = BlockManager(block_size=2, num_blocks=2)
    manager.reserve_for_lengths([3])

    manager.remove_rows([])
    manager.reserve_for_lengths([2])

    assert len(manager.block_tables) == 1
    assert len(manager.block_tables[0]) == 1
    assert all(
        block.ref_count == 0
        for block in manager.blocks
        if block.block_id in manager.free_block_ids
    )
    assert_pool_invariants(manager)


@pytest.mark.parametrize("lengths", [[-1], [1, -1]])
def test_reserve_rejects_negative_lengths_without_mutating_state(lengths):
    manager = BlockManager(block_size=2, num_blocks=2)
    tables = [row.copy() for row in manager.block_tables]
    free = manager.free_block_ids.copy()

    with pytest.raises(ValueError):
        manager.reserve_for_lengths(lengths)

    assert manager.block_tables == tables
    assert manager.free_block_ids == free


def test_reserve_rejects_row_count_changes_without_mutating_state():
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([1, 2])
    tables = [row.copy() for row in manager.block_tables]

    with pytest.raises(ValueError):
        manager.reserve_for_lengths([1])

    assert manager.block_tables == tables


@pytest.mark.parametrize("lengths", [[-1], [5], [1, 1]])
def test_truncate_rejects_invalid_lengths_without_mutating_state(lengths):
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([3])
    tables = [row.copy() for row in manager.block_tables]
    free = manager.free_block_ids.copy()

    with pytest.raises(ValueError):
        manager.truncate(lengths)

    assert manager.block_tables == tables
    assert manager.free_block_ids == free


@pytest.mark.parametrize("rows", [[1], [-1], [0, 0]])
def test_remove_rows_rejects_invalid_rows_without_mutating_state(rows):
    manager = BlockManager(block_size=2, num_blocks=3)
    manager.reserve_for_lengths([1])
    tables = [row.copy() for row in manager.block_tables]
    free = manager.free_block_ids.copy()

    with pytest.raises(ValueError):
        manager.remove_rows(rows)

    assert manager.block_tables == tables
    assert manager.free_block_ids == free


def test_block_tracks_cached_tokens_with_identity_and_reference_count():
    assert Block.__dataclass_fields__.keys() == {"block_id", "ref_count", "hash", "token_ids"}


def test_cached_prefix_is_shared_until_recycled():
    manager = BlockManager(block_size=2, num_blocks=4)
    prompts = [[1, 2, 3], [1, 2, 4]]
    assert manager.reserve_prefill(prompts) == [0, 0]
    for prompt, table in zip(prompts, manager.block_tables, strict=True):
        manager.cache_prefix_blocks(prompt, table, len(prompt))
    shared_id = manager.block_tables[0][0]
    assert manager.block_tables[1][0] == shared_id
    assert manager.blocks[shared_id].ref_count == 2
    assert manager.blocks[shared_id].token_ids == (1, 2)
    assert_pool_invariants(manager)
    manager.remove_rows([])
    assert manager.blocks[shared_id].ref_count == 0
    assert_pool_invariants(manager)
    assert manager.reserve_prefill(prompts) == [2, 2]
    assert [table[0] for table in manager.block_tables] == [shared_id, shared_id]

    manager.remove_rows([])
    shared_hash = manager.blocks[shared_id].hash
    manager.reserve_prefill([[9] * 8])
    assert manager.blocks[shared_id].hash == -1
    assert manager.blocks[shared_id].token_ids is None
    assert manager.hash_to_block_id.get(shared_hash) != shared_id
    manager.remove_rows([])
    assert manager.reserve_prefill(prompts) == [0, 0]


def test_uncached_blocks_recycle_before_cached_prefix_blocks():
    manager = BlockManager(block_size=2, num_blocks=4)
    prompts = [[1, 2, 3], [4, 5, 6]]
    manager.reserve_prefill(prompts)
    for prompt, block_table in zip(prompts, manager.block_tables, strict=True):
        manager.cache_prefix_blocks(prompt, block_table, len(prompt))
    uncached_ids = {manager.block_tables[0][1], manager.block_tables[1][1]}

    manager.remove_rows([])

    assert manager._allocate_block() in uncached_ids
    assert manager._allocate_block() in uncached_ids
    assert_pool_invariants(manager)


def test_hash_collision_does_not_reuse_a_different_block(monkeypatch: pytest.MonkeyPatch):
    manager = BlockManager(block_size=2, num_blocks=4)
    monkeypatch.setattr(manager, "hash_block", lambda parent_hash, token_ids: 7)
    prompts = [[1, 2, 3], [9, 8, 7]]
    manager.reserve_prefill(prompts)
    for prompt, block_table in zip(prompts, manager.block_tables, strict=True):
        manager.cache_prefix_blocks(prompt, block_table, len(prompt))

    cached_block_id = manager.hash_to_block_id[7]
    assert manager.blocks[cached_block_id].token_ids == (1, 2)
    assert manager.blocks[manager.block_tables[1][0]].token_ids is None
    manager.remove_rows([])

    assert manager.reserve_prefill([[9, 8, 7]]) == [0]
    assert manager.block_tables[0][0] != cached_block_id
    assert_pool_invariants(manager)


def test_prefill_reserves_later_prefix_hits_before_recycling_pages():
    manager = BlockManager(block_size=2, num_blocks=4)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    manager.reserve_prefill(prompts)
    for prompt, table in zip(prompts, manager.block_tables, strict=True):
        manager.cache_prefix_blocks(prompt, table, len(prompt))
    hit_id = manager.block_tables[0][0]
    manager.remove_rows([])

    assert manager.reserve_prefill([[9, 10, 11, 12], [1, 2, 13]]) == [0, 2]
    assert manager.block_tables[1][0] == hit_id
    assert manager.blocks[hit_id].ref_count == 1
    assert all(block.hash == -1 for block in manager.blocks if block.block_id != hit_id)


def test_truncate_rejects_partial_cached_page_before_releasing_any_blocks():
    manager = BlockManager(block_size=2, num_blocks=5)
    prompts = [[1, 2, 3], [1, 2, 4]]
    manager.reserve_prefill(prompts)
    for prompt, table in zip(prompts, manager.block_tables, strict=True):
        manager.cache_prefix_blocks(prompt, table, len(prompt))
    tables = [table.copy() for table in manager.block_tables]
    free = manager.free_block_ids.copy()
    with pytest.raises(ValueError, match="cannot truncate within a cached prefix block"):
        manager.truncate([2, 1])

    assert manager.block_tables == tables
    assert manager.free_block_ids == free
    assert manager.blocks[tables[0][0]].ref_count == 2


def test_cache_prefix_blocks_indexes_only_populated_full_pages():
    manager = BlockManager(block_size=2, num_blocks=4)
    tokens = [1, 2, 3, 4, 5]
    manager.reserve_prefill([tokens])
    table = manager.block_tables[0]
    manager.cache_prefix_blocks(tokens, table, up_to_len=3)
    first_hash = manager.blocks[table[0]].hash
    assert first_hash != -1
    assert [manager.blocks[block_id].hash for block_id in table[1:]] == [-1, -1]

    manager.cache_prefix_blocks(tokens, table, up_to_len=5)
    assert manager.blocks[table[0]].hash == first_hash
    assert manager.blocks[table[1]].hash != -1
    assert manager.blocks[table[2]].hash == -1

    manager.remove_rows([])
    assert manager.reserve_prefill([tokens]) == [4]
