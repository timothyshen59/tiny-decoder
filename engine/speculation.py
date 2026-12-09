"""N-gram drafting and greedy verification for a shared batch cursor."""

from .request import Request

NGRAM_SIZE = 3
MAX_LOOKAHEAD = 7
MAX_BATCH_SIZE = 4


def repeat_draft(tokens: list[int], limit: int) -> list[int]:
    suffix_start = len(tokens) - NGRAM_SIZE
    suffix = tokens[suffix_start:]
    for start in range(suffix_start - 1, -1, -1):
        end = start + NGRAM_SIZE
        if tokens[start:end] == suffix:
            pattern = tokens[end:]
            return [pattern[index % len(pattern)] for index in range(limit)]
    return []


def draft_batch(batch: list[Request]) -> list[list[int]]:
    remaining = min(request.remaining_tokens for request in batch)
    lookahead = min(MAX_LOOKAHEAD, remaining - 1)
    if len(batch) > MAX_BATCH_SIZE or not lookahead:
        return []

    drafts = [repeat_draft(request.generated_ids, lookahead) for request in batch]
    width = min(map(len, drafts))
    return [draft[:width] for draft in drafts] if width else []


def verified_width(generated: list[list[int]], drafts: list[list[int]]) -> int:
    width = len(generated[0])
    for index in range(width - 1):
        for row, draft in zip(generated, drafts, strict=True):
            if row[index] != draft[index]:
                return index + 1
    return width
