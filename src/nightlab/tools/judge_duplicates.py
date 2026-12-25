"""`duplicates` judge: near-identical frames regardless of when they were taken."""

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import imagehash
from PIL import Image

from nightlab.kinds import kind_of
from nightlab.preview import load_preview
from nightlab.tools.base import (
    JudgeInput,
    PhotoError,
    ToolContext,
    Verdict,
    check_unknown_options,
)
from nightlab.tools.imageio import open_checked, tiff_dimensions
from nightlab.tools.judge_blur import sharpness_score
from nightlab.tools.ranking import group_details, present_rank_keys

log = logging.getLogger(__name__)

DEFAULT_HASH_DISTANCE = 4
DEFAULT_RANK_BY = ("eyes_open", "sharpness")
#: A better source kind wins before any score: RAW, then TIFF, then JPEG.
KIND_RANK = {"raw": 3, "tiff": 2, "jpeg": 1}
#: Within a kind, a file with a clearly larger pixel count (at least 10 % more) wins.
CLEARLY_LARGER = 1.1
#: Scores this close (relative to the best score of a key) count as equal, so a re-encode
#: whose artefacts add a little apparent sharpness does not beat the larger original.
SCORE_MARGIN = 0.05


@dataclass
class _Entry:
    photo: JudgeInput
    phash: imagehash.ImageHash | None = None
    scores: dict[str, float] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)
    kind_rank: int = 0
    pixels: int = 0  # 0: unknown (a RAW is not opened for it)


class DuplicatesJudge:
    """Groups frames whose perceptual hash is within `hash_distance` of the group's first
    frame (sorted by name), keeps the best of each group (better source first, then the scores
    within a margin, then the larger file) and rejects those of the others that
    are also within `hash_distance` of the best one; the rest are grouped again among
    themselves."""

    name = "duplicates"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"hash_distance", "rank_by"})
        distance = options.get("hash_distance", DEFAULT_HASH_DISTANCE)
        if isinstance(distance, bool) or not isinstance(distance, int) or not 0 <= distance <= 64:
            errors.append(f"hash_distance must be an integer from 0 to 64 (got {distance!r})")
        rank_by = options.get("rank_by", DEFAULT_RANK_BY)
        if (
            not isinstance(rank_by, list | tuple)
            or not rank_by
            or not all(isinstance(key, str) and key for key in rank_by)
        ):
            errors.append(f"rank_by must be a non-empty list of score names (got {rank_by!r})")
        return errors

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        max_distance = int(ctx.options.get("hash_distance", DEFAULT_HASH_DISTANCE))
        rank_by = tuple(ctx.options.get("rank_by", DEFAULT_RANK_BY))
        entries = sorted((self._describe(photo) for photo in photos), key=lambda e: e.photo.stem)

        verdicts: dict[str, Verdict] = {}
        pending = _cluster(entries, max_distance)
        group_id = 0
        while pending:
            members = pending.pop(0)
            if len(members) == 1:
                continue
            group_id += 1
            leftover = self._judge_group(members, rank_by, max_distance, group_id, verdicts)
            pending.extend(_cluster(leftover, max_distance))
        for entry in entries:
            verdicts.setdefault(entry.photo.stem, Verdict(keep=True, hints=tuple(entry.hints)))
        return verdicts

    @staticmethod
    def _describe(photo: JudgeInput) -> _Entry:
        kind = photo.kind or kind_of(photo.working_file) or ""
        entry = _Entry(
            photo,
            scores=dict(photo.scores),
            kind_rank=KIND_RANK.get(kind, 0),
            pixels=_pixels(photo.working_file, kind),
        )
        try:
            preview = load_preview(photo, max_side=512)
            entry.phash = imagehash.phash(Image.fromarray(preview[:, :, ::-1]))
        except Exception as exc:  # a broken file must not fail the whole group
            log.debug("duplicates: no preview of %s: %s", photo.stem, exc)
            entry.hints.append(f"duplicates: could not compare with other shots ({exc})")
        return entry

    @staticmethod
    def _judge_group(
        members: list[_Entry],
        rank_by: tuple[str, ...],
        max_distance: int,
        group_id: int,
        verdicts: dict[str, Verdict],
    ) -> list[_Entry]:
        """Judge one group (all within `max_distance` of its first frame): keep the best frame
        and reject its twins, the frames within `max_distance` of it. Returns the other frames
        (close to the first frame, not to the best one) to be grouped again."""
        contenders = _better_source(members)  # the frames the scores are compared on
        keys, _ = present_rank_keys(
            "duplicates", rank_by, {m.photo.stem: m.scores for m in contenders}
        )
        sharpness: dict[str, float] = {}
        if not keys:
            for member in members:
                try:
                    sharpness[member.photo.stem] = sharpness_score(load_preview(member.photo))
                except PhotoError:
                    sharpness[member.photo.stem] = 0.0
        if sharpness:
            values: dict[str, Mapping[str, float]] = {
                s: {"sharpness": v} for s, v in sharpness.items()
            }
            keys = ["sharpness"]
        else:
            values = {m.photo.stem: m.scores for m in members}
        best = _pick_best(contenders, values, keys)
        twins = [m for m in members if m is not best and _close(best, m, max_distance)]
        _, hint = present_rank_keys(
            "duplicates",
            rank_by,
            {m.photo.stem: m.scores for m in contenders if m is best or m in twins},
        )
        scores = {"duplicate_group": float(group_id), "duplicate_size": float(len(twins) + 1)}
        details = group_details(
            "duplicates", (m.photo.stem for m in [best, *twins]), [best.photo.stem], best.photo.stem
        )
        for member in [best, *twins]:
            own = dict(scores)
            if sharpness:
                own["sharpness"] = sharpness[member.photo.stem]
            if member is best:
                hints = [*member.hints, hint] if hint else member.hints
                verdicts[member.photo.stem] = Verdict(
                    True, scores=own, hints=hints, details=details
                )
            else:
                verdicts[member.photo.stem] = Verdict(
                    False,
                    f"duplicate of {best.photo.stem}",
                    scores=own,
                    hints=member.hints,
                    details=details,
                )
        return [m for m in members if m is not best and all(m is not twin for twin in twins)]


def _pixels(path: Path, kind: str) -> int:
    """Pixel count read from the header of a JPEG or TIFF; 0 if unknown or unreadable."""
    try:
        if kind == "tiff":
            width, height = tiff_dimensions(path)
            return width * height
        if kind == "jpeg":
            with open_checked(path) as img:
                return img.width * img.height
    except Exception:  # a broken file must not fail the whole group
        return 0
    return 0


def _better_source(members: list[_Entry]) -> list[_Entry]:
    """The members with the best source: the best kind, then, among those, every file that
    is not clearly smaller (by `CLEARLY_LARGER`) than the largest one; a file whose pixel count
    is unknown (0) is never dropped for its resolution."""
    top_kind = max(m.kind_rank for m in members)
    kept = [m for m in members if m.kind_rank == top_kind]
    top_pixels = max(m.pixels for m in kept)
    return [m for m in kept if not m.pixels or m.pixels * CLEARLY_LARGER > top_pixels]


def _pick_best(
    candidates: list[_Entry], values: Mapping[str, Mapping[str, float]], keys: Sequence[str]
) -> _Entry:
    """The best of `candidates`: on each key in turn only those within `SCORE_MARGIN` of the
    best score stay (a missing score is worse than any); of those left the larger file wins,
    then the first name."""
    for key in keys:
        scored = {m.photo.stem: values[m.photo.stem].get(key, -math.inf) for m in candidates}
        top = max(scored.values())
        candidates = [
            m for m in candidates if scored[m.photo.stem] >= top - SCORE_MARGIN * abs(top)
        ]
    return min(candidates, key=lambda m: (-_file_size(m.photo.working_file), m.photo.stem))


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _close(first: _Entry, second: _Entry, max_distance: int) -> bool:
    """Are both hashes known and at most `max_distance` apart?"""
    if first.phash is None or second.phash is None:
        return False
    return int(first.phash - second.phash) <= max_distance


def _cluster(entries: Sequence[_Entry], max_distance: int) -> list[list[_Entry]]:
    """Group frames (in name order) that are close to the first frame of their group."""
    groups: list[list[_Entry]] = []
    for entry in sorted(entries, key=lambda e: e.photo.stem):
        for members in groups:
            if _close(members[0], entry, max_distance):
                members.append(entry)
                break
        else:
            groups.append([entry])
    return groups
