"""Ranking helper shared by the cull judges `duplicates` and `series`."""

from collections.abc import Mapping, Sequence


def usable_rank_keys(
    tool: str, rank_by: Sequence[str], scores: Mapping[str, Mapping[str, float]]
) -> tuple[list[str], str | None]:
    """Helper: the `rank_by` keys that every photo (stem -> scores) has, and a short hint
    naming the keys dropped because only some photos lack them, with those photos. A key that
    no photo has (no earlier tool scores it) is dropped without a hint."""
    keys = [key for key in rank_by if all(key in own for own in scores.values())]
    parts = []
    for key in rank_by:
        if key not in keys and any(key in own for own in scores.values()):
            names = sorted(stem for stem, own in scores.items() if key not in own)
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            parts.append(f"{key} (missing for {shown})")
    if not parts:
        return keys, None
    return keys, f"{tool}: rank_by not used: {'; '.join(parts)}"
