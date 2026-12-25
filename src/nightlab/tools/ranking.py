"""Helpers shared by the cull judges `duplicates` and `series`: ranking and group details."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def present_rank_keys(
    tool: str, rank_by: Sequence[str], scores: Mapping[str, Mapping[str, float]]
) -> tuple[list[str], str | None]:
    """The `rank_by` keys that at least one photo (stem -> scores) has, and a short hint
    naming the photos that lack one of them (they rank last on it). A key that no photo has
    (no earlier tool scores it) is dropped without a hint."""
    keys = [key for key in rank_by if any(key in own for own in scores.values())]
    parts = []
    for key in keys:
        names = sorted(stem for stem, own in scores.items() if key not in own)
        if names:
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            parts.append(f"{key} missing for {shown}, ranked last on it")
    return keys, (f"{tool}: {'; '.join(parts)}" if parts else None)


def rank_tuple(own: Mapping[str, float], keys: Sequence[str]) -> tuple[float, ...]:
    """Sort key of one photo: best first on every key, a missing score after all others."""
    return tuple(-own[key] if key in own else float("inf") for key in keys)


def group_details(
    kind: str, members: Iterable[str], kept: Iterable[str], best: str
) -> dict[str, Any]:
    """What every judge of a group reports about it in `Verdict.details`: the key (the first
    member's name, so the same members give the same key in every run), the kind
    (`"series"` or `"duplicates"`), the members and the kept ones in name order, and the best."""
    names = sorted(members)
    return {
        "group_key": names[0],
        "group_kind": kind,
        "members": names,
        "kept": sorted(kept),
        "best": best,
    }
