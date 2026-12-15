"""Manage fixed-size KV blocks and request block tables."""

from array import array
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import blake2b


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    hash: int = -1


class BlockManager:
    def __init__(self, block_size: int, num_blocks: int) -> None:
        if block_size < 1 or num_blocks < 1:
            raise ValueError("block_size and num_blocks must be positive")

        self.block_size = block_size
        self.peak_blocks = 0
        self.blocks = [Block(block_id) for block_id in range(num_blocks)]

        self.free: OrderedDict[int, None] = OrderedDict.fromkeys(reversed(range(num_blocks)))
        self.hash_to_block_id: dict[int, int] = {}
        self.tables: list[list[int]] = []

    def reserve_prefill(self, prompts: list[list[int]]) -> list[int]:
        """Reserve prompt blocks and return the cached token count per row."""
        assert not self.tables

        tables: list[list[int]] = []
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
                block_start = block_index * self.block_size
                block_end = block_start + self.block_size
                block_tokens = prompt[block_start:block_end]
                parent_hash = self.hash_block(parent_hash, block_tokens)
                block_id = self.hash_to_block_id.get(parent_hash)
                if block_id is None:
                    break
                table.append(block_id)
                cached_block_ids.add(block_id)

            target_block_count = self.blocks_for_length(len(prompt))
            blocks_needed += target_block_count - len(table)
            block_counts.append(target_block_count)
            cached_lengths.append(len(table) * self.block_size)
            tables.append(table)

        # Each cached block leaves the free pool once, even when several rows share it.
        blocks_needed += len(cached_block_ids)
        if blocks_needed > len(self.free):
            raise MemoryError("KV block pool exhausted")

        # Acquire all prefix hits before allocation can recycle any of them.
        for table in tables:
            for block_id in table:
                self.acquire_block(block_id)

        self.reserve_blocks(tables, block_counts)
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

            block_start = block_index * self.block_size
            block_end = block_start + self.block_size
            block_tokens = token_ids[block_start:block_end]
            parent_hash = self.hash_block(parent_hash, block_tokens)
            cached_block_id = self.hash_to_block_id.get(parent_hash)

            if cached_block_id is None:
                block.hash = parent_hash
                self.hash_to_block_id[parent_hash] = block_id
            else:
                self.acquire_block(cached_block_id)
                block_table[block_index] = cached_block_id
                self.release_block(block_id)

    def reserve_for_lengths(self, lengths: list[int]) -> None:
        if self.tables and len(self.tables) != len(lengths):
            raise ValueError("KV lengths must match the request block tables")

        tables = self.tables
        if not tables:
            tables = [[] for _ in lengths]

        block_counts: list[int] = []
        blocks_needed = 0
        for table, length in zip(tables, lengths, strict=True):
            if length < 0:
                raise ValueError("KV lengths cannot be negative")

            target_block_count = self.blocks_for_length(length)
            block_counts.append(target_block_count)
            missing_blocks = target_block_count - len(table)
            if missing_blocks > 0:
                blocks_needed += missing_blocks

        if blocks_needed > len(self.free):
            raise MemoryError("KV block pool exhausted")

        self.reserve_blocks(tables, block_counts)

    def reserve_blocks(self, tables: list[list[int]], block_counts: list[int]) -> None:
        """Extend each table to its target block count after capacity has been checked."""
        for table, target_block_count in zip(tables, block_counts, strict=True):
            while len(table) < target_block_count:
                block_id, _ = self.free.popitem()
                block = self.blocks[block_id]
                if block.hash != -1:
                    del self.hash_to_block_id[block.hash]
                    block.hash = -1

                block.ref_count = 1
                table.append(block_id)

        self.tables = tables
        used_blocks = len(self.blocks) - len(self.free)
        self.peak_blocks = max(self.peak_blocks, used_blocks)

    def truncate(self, lengths: list[int]) -> None:
        if len(lengths) != len(self.tables):
            raise ValueError("KV lengths must match the request block tables")

        # Check every row before releasing any blocks.
        block_counts: list[int] = []
        for table, length in zip(self.tables, lengths, strict=True):
            if length < 0:
                raise ValueError("KV lengths cannot be negative")

            target_block_count = self.blocks_for_length(length)
            if target_block_count > len(table):
                raise ValueError("truncate length exceeds reserved KV blocks")

            tail_tokens = length % self.block_size
            if tail_tokens:
                tail_block_id = table[target_block_count - 1]
                if self.blocks[tail_block_id].hash != -1:
                    raise ValueError("cannot truncate within a cached prefix block")
            block_counts.append(target_block_count)

        for table, target_block_count in zip(self.tables, block_counts, strict=True):
            removed_block_ids = table[target_block_count:]
            for block_id in reversed(removed_block_ids):
                self.release_block(block_id)
            del table[target_block_count:]

    def keep_rows(self, rows: list[int]) -> None:
        surviving_rows: set[int] = set()
        surviving_tables: list[list[int]] = []
        for row in rows:
            if row < 0 or row >= len(self.tables):
                raise ValueError("invalid surviving KV rows")
            if row in surviving_rows:
                raise ValueError("invalid surviving KV rows")
            surviving_rows.add(row)
            surviving_tables.append(self.tables[row])

        for row, table in enumerate(self.tables):
            if row not in surviving_rows:
                for block_id in reversed(table):
                    self.release_block(block_id)

        self.tables = surviving_tables

    def acquire_block(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if block.ref_count == 0:
            del self.free[block_id]
        block.ref_count += 1

    def release_block(self, block_id: int) -> None:
        block = self.blocks[block_id]
        block.ref_count -= 1
        if block.ref_count == 0:
            self.free[block_id] = None
            if block.hash != -1:
                # Allocation pops from the back so uncached blocks are recycled first.
                self.free.move_to_end(block_id, last=False)

    def blocks_for_length(self, length: int) -> int:
        return (length + self.block_size - 1) // self.block_size

    @staticmethod
    def hash_block(parent_hash: int, token_ids: list[int]) -> int:
        parent_bytes = parent_hash.to_bytes(16, "little")
        token_bytes = array("q", token_ids).tobytes()
        h = blake2b(digest_size=16)
        h.update(parent_bytes + token_bytes)
        
        return int.from_bytes(h.digest(), "little")
