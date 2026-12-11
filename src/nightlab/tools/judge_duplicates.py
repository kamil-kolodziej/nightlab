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
from nightlab.tools.source_quality import SourceQuality, rank_key, source_quality

log = logging.getLogger(__name__)

DEFAULT_HASH_DISTANCE = 4
DEFAULT_RANK_BY = ("eyes_open", "sharpness")
#: Compare the source of the photos before the scores of the preview: the artefacts of a
#: JPEG make a copy look sharper than the original (#5).
PREFER_SOURCE = True


@dataclass
class _Entry:
    photo: JudgeInput
    phash: imagehash.ImageHash | None = None
    scores: dict[str, float] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)
    quality: SourceQuality = field(default_factory=SourceQuality)


class DuplicatesJudge:
    """Groups frames whose perceptual hash is within `hash_distance` of the group's first
    frame (sorted by name), keeps the best of each group and rejects the others."""

    name = "duplicates"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        errors = check_unknown_options(options, {"hash_distance", "rank_by", "prefer_source"})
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
        prefer_source = options.get("prefer_source", PREFER_SOURCE)
        if not isinstance(prefer_source, bool):
            errors.append(f"prefer_source must be true or false (got {prefer_source!r})")
        return errors

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        max_distance = int(ctx.options.get("hash_distance", DEFAULT_HASH_DISTANCE))
        rank_by = tuple(ctx.options.get("rank_by", DEFAULT_RANK_BY))
        prefer_source = bool(ctx.options.get("prefer_source", PREFER_SOURCE))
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
            if len(members) > 1:
                group_id += 1
                self._judge_group(members, rank_by, group_id, verdicts, prefer_source)
        for entry in entries:
            verdicts.setdefault(entry.photo.stem, Verdict(keep=True, hints=tuple(entry.hints)))
        return verdicts

    @staticmethod
    def _describe(photo: JudgeInput) -> _Entry:
        entry = _Entry(photo, scores=dict(photo.scores), quality=source_quality(photo))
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
        group_id: int,
        verdicts: dict[str, Verdict],
        prefer_source: bool = PREFER_SOURCE,
    ) -> None:
        keys = [key for key in rank_by if all(key in m.scores for m in members)]
        computed = not keys
        if computed:
            keys = ["sharpness"]
            for member in members:
                try:
                    member.scores["sharpness"] = sharpness_score(load_preview(member.photo))
                except PhotoError:
                    member.scores["sharpness"] = 0.0
        ranked = sorted(
            members,
            key=lambda m: (rank_key(m.quality, m.scores, keys, prefer_source), m.photo.stem),
        )
        best = ranked[0].photo.stem
        for position, member in enumerate(ranked):
            scores = {"duplicate_group": float(group_id), "duplicate_size": float(len(members))}
            scores.update(member.quality.scores())
            if computed:
                scores["sharpness"] = member.scores["sharpness"]
            if position == 0:
                verdicts[member.photo.stem] = Verdict(True, scores=scores, hints=member.hints)
            else:
                verdicts[member.photo.stem] = Verdict(
                    False, f"duplicate of {best}", scores=scores, hints=member.hints
                )
