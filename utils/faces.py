"""Pick which faces to show first in the dashboard."""


def split_suspicious(scores: list[float], threshold: float, limit: int) -> tuple[list[int], list[int]]:
    """Return (suspicious, rest) as positions in scores, highest score first.

    Suspicious = scoring at or above threshold, at most limit of them. Everything else is in rest."""
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    count = min(limit, sum(score >= threshold for score in scores))
    return ranked[:count], ranked[count:]
