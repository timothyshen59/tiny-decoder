"""Manage fixed-size KV blocks and request block tables."""

from array import array
from collections import deque
from dataclasses import dataclass
from hashlib import blake2b


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    hash: int = -1
    token_ids: tuple[int, ...] | None = None

    def reset(self) -> None:
        self.ref_count = 0
        self.hash = -1
        self.token_ids = None

    def update(self, block_hash: int, token_ids: list[int]) -> None:
        self.hash = block_hash
        self.token_ids = tuple(token_ids)


class BlockManager:
    def __init__(self, block_size: int, num_blocks: int) -> None:
        if block_size < 1 or num_blocks < 1:
            raise ValueError("block_size and num_blocks must be positive")

        self.block_size = block_size
        self.peak_blocks = 0
        self.blocks = [Block(block_id) for block_id in range(num_blocks)]

        self.free_block_ids = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.hash_to_block_id: dict[int, int] = {}
        self.block_tables: list[list[int]] = []

    def reserve_prefill(self, prompts: list[list[int]]) -> list[int]:
        """Reserve prompt blocks and return the cached token count per row."""
        assert not self.block_tables

        block_tables: list[list[int]] = []
        block_counts: list[int] = []
        cached_lengths: list[int] = []
        cached_block_ids: set[int] = set()
        blocks_needed = 0

        for prompt in prompts:
            table: list[int] = []
            parent_hash = 0

            # Leave a query token for the next-token logits.
            cacheable_block_count = (len(prompt) - 1) // self.block_size
            for block_index in range(cacheable_block_count):
                parent_hash = self._block_hash(parent_hash, prompt, block_index)
                block_id = self.hash_to_block_id.get(parent_hash)
                block_start = block_index * self.block_size
                block_end = block_start + self.block_size
                block_tokens = prompt[block_start:block_end]
                if block_id is None or self.blocks[block_id].token_ids != tuple(block_tokens):
                    break
                table.append(block_id)
                cached_block_ids.add(block_id)

            target_block_count = self.blocks_for_length(len(prompt))
            blocks_needed += target_block_count - len(table)
            block_counts.append(target_block_count)
            cached_lengths.append(len(table) * self.block_size)
            block_tables.append(table)

        # Each cached block leaves the free pool once, even when several rows share it.
        blocks_needed += len(cached_block_ids)
        if blocks_needed > len(self.free_block_ids):
            raise MemoryError("KV block pool exhausted")

        # Acquire all prefix hits before allocation can recycle any of them.
        for table in block_tables:
            for block_id in table:
                self.acquire(block_id)

        self._reserve_blocks(block_tables, block_counts)
        return cached_lengths

    def cache_prefix_blocks(
        self, token_ids: list[int], block_table: list[int], up_to_len: int,
    ) -> None:
        """Index full blocks with written KV and replace duplicate block IDs in the table."""
        parent_hash = 0
        full_block_count = up_to_len // self.block_size

        for block_index in range(full_block_count):
            block_id = block_table[block_index]
            block = self.blocks[block_id]
            if block.hash != -1:
                parent_hash = block.hash
                continue

            block_tokens = token_ids[
                block_index * self.block_size:(block_index + 1) * self.block_size
            ]
            assert len(block_tokens) == self.block_size
            parent_hash = self._block_hash(parent_hash, token_ids, block_index)
            cached_block_id = self.hash_to_block_id.get(parent_hash)

            if cached_block_id is None:
                block.update(parent_hash, block_tokens)
                self.hash_to_block_id[parent_hash] = block_id
            elif self.blocks[cached_block_id].token_ids != tuple(block_tokens):
                # Keep the existing mapping when two different blocks collide.
                break
            else:
                self.acquire(cached_block_id)
                block_table[block_index] = cached_block_id
                self.release(block_id)

    def reserve_for_lengths(self, lengths: list[int]) -> None:
        block_counts = self._validate_lengths(lengths, allow_uninitialized=True)
        block_tables = self.block_tables
        if not block_tables:
            block_tables = [[] for _ in lengths]

        blocks_needed = 0
        for table, target_block_count in zip(block_tables, block_counts, strict=True):
            missing_blocks = target_block_count - len(table)
            if missing_blocks > 0:
                blocks_needed += missing_blocks

        if blocks_needed > len(self.free_block_ids):
            raise MemoryError("KV block pool exhausted")

        self._reserve_blocks(block_tables, block_counts)

    def _reserve_blocks(self, block_tables: list[list[int]], block_counts: list[int]) -> None:
        """Extend each table to its target block count after capacity has been checked."""
        for table, target_block_count in zip(block_tables, block_counts, strict=True):
            while len(table) < target_block_count:
                table.append(self._allocate_block())

        self.block_tables = block_tables

    def _allocate_block(self) -> int:
        if not self.free_block_ids:
            raise MemoryError("KV block pool exhausted")

        block_id = self.free_block_ids[0]
        block = self.blocks[block_id]
        assert block.ref_count == 0
        assert block_id not in self.used_block_ids

        self.free_block_ids.popleft()

        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]

        block.reset()
        block.ref_count = 1
        self.used_block_ids.add(block_id)
        self.peak_blocks = max(self.peak_blocks, len(self.used_block_ids))

        return block_id

    def _deallocate_block(self, block_id: int) -> None:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        assert block_id in self.used_block_ids

        self.used_block_ids.remove(block_id)
        if block.hash == -1:
            self.free_block_ids.appendleft(block_id)
        else:
            self.free_block_ids.append(block_id)

    def _block_hash(self, parent_hash: int, tokens: list[int], block_index: int) -> int:
        block_start = block_index * self.block_size
        block_end = block_start + self.block_size
        block_tokens = tokens[block_start:block_end]

        assert len(block_tokens) == self.block_size
        return self.hash_block(parent_hash, block_tokens)

    def _validate_lengths(
        self, lengths: list[int], *, allow_uninitialized: bool,
    ) -> list[int]:
        if len(lengths) != len(self.block_tables) and (
            not allow_uninitialized or self.block_tables
        ):
            raise ValueError("KV lengths must match the request block tables")

        block_counts: list[int] = []
        for length in lengths:
            if length < 0:
                raise ValueError("KV lengths cannot be negative")
            block_counts.append(self.blocks_for_length(length))
        return block_counts

    def _release_blocks(self, block_ids: list[int]) -> None:
        for block_id in reversed(block_ids):
            self.release(block_id)

    def truncate(self, lengths: list[int]) -> None:
        block_counts = self._validate_lengths(lengths, allow_uninitialized=False)
        for table, length, target_block_count in zip(
            self.block_tables, lengths, block_counts, strict=True,
        ):
            if target_block_count > len(table):
                raise ValueError("truncate length exceeds reserved KV blocks")

            tail_tokens = length % self.block_size
            if tail_tokens:
                tail_block_id = table[target_block_count - 1]
                if self.blocks[tail_block_id].hash != -1:
                    raise ValueError("cannot truncate within a cached prefix block")

        for table, target_block_count in zip(self.block_tables, block_counts, strict=True):
            removed_block_ids = table[target_block_count:]
            self._release_blocks(removed_block_ids)
            del table[target_block_count:]

    def remove_rows(self, rows: list[int]) -> None:
        surviving_rows: set[int] = set()
        surviving_tables: list[list[int]] = []
        for row in rows:
            if row < 0 or row >= len(self.block_tables):
                raise ValueError("invalid surviving KV rows")
            if row in surviving_rows:
                raise ValueError("invalid surviving KV rows")
            surviving_rows.add(row)
            surviving_tables.append(self.block_tables[row])

        for row, table in enumerate(self.block_tables):
            if row not in surviving_rows:
                self._release_blocks(table)

        self.block_tables = surviving_tables

    def acquire(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if block.ref_count == 0:
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)
        else:
            assert block_id in self.used_block_ids
        block.ref_count += 1
        self.peak_blocks = max(self.peak_blocks, len(self.used_block_ids))


    def release(self, block_id: int) -> None:
        block = self.blocks[block_id]
        assert block.ref_count > 0
        assert block_id in self.used_block_ids
        block.ref_count -= 1
        if block.ref_count == 0:
            self._deallocate_block(block_id)

    def blocks_for_length(self, length: int) -> int:
        return (length + self.block_size - 1) // self.block_size

    @staticmethod
    def hash_block(parent_hash: int, token_ids: list[int]) -> int:
        parent_bytes = parent_hash.to_bytes(16, "little")
        token_bytes = array("q", token_ids).tobytes()
        h = blake2b(digest_size=16)
        h.update(parent_bytes + token_bytes)

        return int.from_bytes(h.digest(), "little")
