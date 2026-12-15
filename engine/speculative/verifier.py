"""Choose the common accepted width for a batch of speculative tokens."""


def verified_width(generated: list[list[int]], drafts: list[list[int]]) -> int:
    """Count the matching prefix plus the target's next token for each row."""
    width = len(generated[0])
    for index in range(width - 1):
        for row, draft in zip(generated, drafts, strict=True):
            if row[index] != draft[index]:
                return index + 1
    return width
