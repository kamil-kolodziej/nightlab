"""`duplicates` judge: near-identical frames regardless of when they were taken."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import imagehash
from PIL import Image

from nightlab.preview import load_preview
from nightlab.tools.base import (
    JudgeInput,
    PhotoError,
    ToolContext,
    Verdict,
    check_unknown_options,
)
from nightlab.tools.judge_blur import sharpness_score
from nightlab.tools.ranking import rank_tuple, usable_rank_keys

log = logging.getLogger(__name__)

DEFAULT_HASH_DISTANCE = 4
DEFAULT_RANK_BY = ("eyes_open", "sharpness")


@dataclass
class _Entry:
    photo: JudgeInput
    phash: imagehash.ImageHash | None = None
    scores: dict[str, float] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)


class DuplicatesJudge:
    """Groups frames whose perceptual hash is within `hash_distance` of the group's first
    frame (sorted by name), keeps the best of each group and rejects those of the others that
    are also within `hash_distance` of the best one."""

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

        groups: list[list[_Entry]] = []
        for entry in entries:
            for members in groups:
                anchor = members[0].phash
                if (
                    anchor is not None
                    and entry.phash is not None
                    and int(anchor - entry.phash) <= max_distance
                ):
                    members.append(entry)
                    break
            else:
                groups.append([entry])

        verdicts: dict[str, Verdict] = {}
        group_id = 0
        for members in groups:
            if len(members) > 1 and self._judge_group(
                members, rank_by, max_distance, group_id + 1, verdicts
            ):
                group_id += 1
        for entry in entries:
            verdicts.setdefault(entry.photo.stem, Verdict(keep=True, hints=tuple(entry.hints)))
        return verdicts

    @staticmethod
    def _describe(photo: JudgeInput) -> _Entry:
        entry = _Entry(photo, scores=dict(photo.scores))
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
    ) -> bool:
        """Judge one group of frames that are all within `max_distance` of its first frame.
        Only frames within `max_distance` of the best frame are rejected as its twins; the
        others stay unjudged (kept). Returns whether any twin was found."""
        keys, hint = usable_rank_keys(
            "duplicates", rank_by, {m.photo.stem: m.scores for m in members}
        )
        computed = not keys
        if computed:
            keys = ["sharpness"]
            for member in members:
                try:
                    member.scores["sharpness"] = sharpness_score(load_preview(member.photo))
                except PhotoError:
                    member.scores["sharpness"] = 0.0
        ranked = sorted(members, key=lambda m: (rank_tuple(m.scores, keys), m.photo.stem))
        best = ranked[0]
        best_hash = best.phash
        twins = [
            m
            for m in ranked[1:]
            if best_hash is not None
            and m.phash is not None
            and int(best_hash - m.phash) <= max_distance
        ]
        if not twins:
            return False
        scores = {"duplicate_group": float(group_id), "duplicate_size": float(len(twins) + 1)}
        for member in [best, *twins]:
            own = dict(scores)
            if computed:
                own["sharpness"] = member.scores["sharpness"]
            if member is best:
                hints = [*member.hints, hint] if hint else member.hints
                verdicts[member.photo.stem] = Verdict(True, scores=own, hints=hints)
            else:
                verdicts[member.photo.stem] = Verdict(
                    False, f"duplicate of {best.photo.stem}", scores=own, hints=member.hints
                )
        return True
