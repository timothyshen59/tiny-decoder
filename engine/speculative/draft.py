"""Build batch-aligned n-gram token drafts."""

from ..core.request import Request

NGRAM_SIZE = 3
MAX_LOOKAHEAD = 7


def repeat_draft(tokens: list[int], limit: int) -> list[int]:
    suffix_start = len(tokens) - NGRAM_SIZE
    suffix = tokens[suffix_start:]
    for start in range(suffix_start - 1, -1, -1):
        end = start + NGRAM_SIZE
        if tokens[start:end] == suffix:
            pattern = tokens[end:]
            return [pattern[index % len(pattern)] for index in range(limit)]
    return []


def draft_batch(batch: list[Request], lookahead: int = MAX_LOOKAHEAD) -> list[list[int]]:
    remaining = min(request.remaining_tokens for request in batch)
    lookahead = min(lookahead, remaining - 1)
    if lookahead < 1:
        return []

    drafts = [repeat_draft(request.generated_ids, lookahead) for request in batch]
    width = min(map(len, drafts))
    return [draft[:width] for draft in drafts] if width else []
