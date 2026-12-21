"""Small, pure metric functions, so they are easy to test and to explain."""

import unicodedata


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose correct chunk is in the top k. A rank of None means not found."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    """Mean Reciprocal Rank: 1st place scores 1, 2nd 0.5, 3rd 0.33, not found 0."""
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def normalise(text: str) -> str:
    """LLMs often return curly quotes and special spaces; make them comparable."""
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'")
    return " ".join(text.lower().split())


def _cell(value):
    return round(float(value), 1) if isinstance(value, (int, float)) else str(value).strip().lower()


def same_result(gold: list[list], actual: list[list]) -> bool:
    """Execution accuracy: compare query RESULTS, because many different SQL texts are correct.

    Row order and extra columns are ignored; the number of rows must match.
    """
    if len(gold) != len(actual):
        return False
    remaining = [[_cell(v) for v in row] for row in actual]
    for row in gold:
        wanted = [_cell(v) for v in row]
        match = next((r for r in remaining if all(v in r for v in wanted)), None)
        if match is None:
            return False
        remaining.remove(match)
    return True
