"""`series` judge: groups burst shots of one scene and keeps only the best of each."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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
from nightlab.tools.exif import BurstInfo, burst_info, read_burst_info, read_capture_timestamp
from nightlab.tools.judge_blur import sharpness_score

log = logging.getLogger(__name__)

DEFAULT_GAP_SECONDS = 2.0
DEFAULT_HASH_DISTANCE = 12
DEFAULT_MAX_SPAN_SECONDS = 10.0
DEFAULT_RANK_BY = ("eyes_open", "sharpness")


@dataclass
class _Shot:
    photo: JudgeInput
    time: float | None
    phash: imagehash.ImageHash | None = None
    scores: dict[str, float] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)
    burst: BurstInfo | None = None


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


class SeriesJudge:
    """Keeps the best `keep` shots of every series and rejects the alternatives.

    Consecutive shots (sorted by capture time) belong to one series if they are at most
    `gap_seconds` apart, look like the first shot of the series (perceptual-hash distance at
    most `hash_distance`) and are at most `max_span_seconds` after that first shot. This
    keeps a slowly changing scene from chaining into one endless series.
    """

    name = "series"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        allowed = {
            "gap_seconds",
            "hash_distance",
            "keep",
            "rank_by",
            "max_span_seconds",
            "use_exiftool",
        }
        errors = check_unknown_options(options, allowed)
        if options.get("use_exiftool", "auto") not in ("auto", "no"):
            errors.append('use_exiftool must be "auto" or "no"')
        gap = options.get("gap_seconds", DEFAULT_GAP_SECONDS)
        if not _is_number(gap) or gap < 0:
            errors.append(f"gap_seconds must be a number >= 0 (got {gap!r})")
        span = options.get("max_span_seconds", DEFAULT_MAX_SPAN_SECONDS)
        if not _is_number(span) or span <= 0:
            errors.append(f"max_span_seconds must be a number > 0 (got {span!r})")
        distance = options.get("hash_distance", DEFAULT_HASH_DISTANCE)
        if isinstance(distance, bool) or not isinstance(distance, int) or not 0 <= distance <= 64:
            errors.append(f"hash_distance must be an integer from 0 to 64 (got {distance!r})")
        keep = options.get("keep", 1)
        if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
            errors.append(f"keep must be an integer >= 1 (got {keep!r})")
        rank_by = options.get("rank_by", DEFAULT_RANK_BY)
        if (
            not isinstance(rank_by, list | tuple)
            or not rank_by
            or not all(isinstance(key, str) and key for key in rank_by)
        ):
            errors.append(f"rank_by must be a non-empty list of score names (got {rank_by!r})")
        return errors

    def judge_group(self, photos: Sequence[JudgeInput], ctx: ToolContext) -> Mapping[str, Verdict]:
        gap = float(ctx.options.get("gap_seconds", DEFAULT_GAP_SECONDS))
        max_distance = int(ctx.options.get("hash_distance", DEFAULT_HASH_DISTANCE))
        max_span = float(ctx.options.get("max_span_seconds", DEFAULT_MAX_SPAN_SECONDS))
        keep = int(ctx.options.get("keep", 1))
        rank_by = tuple(ctx.options.get("rank_by", DEFAULT_RANK_BY))

        shots = [self._describe(photo) for photo in photos]
        if ctx.options.get("use_exiftool", "auto") != "no":
            sources = {s.photo.stem: _sources(s.photo) for s in shots}
            infos = read_burst_info([p for files in sources.values() for p in files])
            for shot in shots:
                shot.burst = burst_info(sources[shot.photo.stem], infos)
        series = _build_series(shots, gap, max_distance, max_span)
        verdicts: dict[str, Verdict] = {}
        series_id = 0
        for members in series:
            if len(members) < 2:
                continue
            series_id += 1
            self._rank_and_judge(members, keep, rank_by, series_id, verdicts)
        for shot in shots:
            verdicts.setdefault(shot.photo.stem, Verdict(keep=True, hints=tuple(shot.hints)))
        return verdicts

    @staticmethod
    def _describe(photo: JudgeInput) -> _Shot:
        """Capture time and perceptual hash of a photo (photos without a time stay alone)."""
        sources = _sources(photo)
        shot = _Shot(photo, None, scores=dict(photo.scores))
        try:
            shot.time = read_capture_timestamp(sources)
        except Exception as exc:  # a broken file must not fail the whole group
            log.debug("series: no capture time of %s: %s", photo.stem, exc)
            shot.hints.append(f"series: capture time unreadable, not grouped ({exc})")
        if shot.time is None:
            return shot
        try:
            preview = load_preview(photo, max_side=512)
            shot.phash = imagehash.phash(Image.fromarray(preview[:, :, ::-1]))
        except Exception as exc:
            log.debug("series: no preview of %s: %s", photo.stem, exc)
            shot.hints.append(f"series: could not compare with neighbouring shots ({exc})")
        return shot

    @staticmethod
    def _rank_and_judge(
        members: list[_Shot],
        keep: int,
        rank_by: tuple[str, ...],
        series_id: int,
        verdicts: dict[str, Verdict],
    ) -> None:
        keys = [key for key in rank_by if all(key in m.scores for m in members)]
        computed = False
        if not keys:
            computed = True
            keys = ["sharpness"]
            for member in members:
                member.scores["sharpness"] = _own_sharpness(member.photo)
        ranked = sorted(
            members,
            key=lambda m: (tuple(-m.scores[k] for k in keys), m.time or 0.0, m.photo.stem),
        )
        best = ranked[0].photo.stem
        for position, member in enumerate(ranked):
            scores = {"series_id": float(series_id), "series_size": float(len(members))}
            if computed:
                scores["sharpness"] = member.scores["sharpness"]
            hints = tuple(member.hints)
            if position < keep:
                verdicts[member.photo.stem] = Verdict(keep=True, scores=scores, hints=hints)
            else:
                verdicts[member.photo.stem] = Verdict(
                    keep=False,
                    reason=f"series: alternative to {best}",
                    scores=scores,
                    hints=hints,
                )


def _sources(photo: JudgeInput) -> list[Path]:
    return list(photo.source_files) or [photo.working_file]


def _same_burst(previous: _Shot, shot: _Shot) -> bool:
    """Does the camera say that `shot` directly follows `previous` in one burst?"""
    first, second = previous.burst, shot.burst
    if first is None or second is None:
        return False
    if first.uuid and first.uuid == second.uuid:
        return True
    return (
        first.continuous
        and second.continuous
        and first.sequence_index is not None
        and second.sequence_index == first.sequence_index + 1
    )


def _own_sharpness(photo: JudgeInput) -> float:
    try:
        return sharpness_score(load_preview(photo))
    except PhotoError:
        return 0.0


def _build_series(
    shots: list[_Shot], gap: float, max_distance: int, max_span: float
) -> list[list[_Shot]]:
    """Group the shots with a capture time; the others are returned as single-shot series."""
    timed = sorted((s for s in shots if s.time is not None), key=lambda s: (s.time, s.photo.stem))
    series: list[list[_Shot]] = []
    for shot in timed:
        if series and _belongs_to(series[-1], shot, gap, max_distance, max_span):
            series[-1].append(shot)
        else:
            series.append([shot])
    series.extend([s] for s in shots if s.time is None)
    return series


def _belongs_to(
    members: list[_Shot], shot: _Shot, gap: float, max_distance: int, max_span: float
) -> bool:
    """Does `shot` continue the series? Time is compared with the previous shot (gap) and the
    first one (span); the look is compared with the first shot (the anchor)."""
    anchor, previous = members[0], members[-1]
    if anchor.time is None or previous.time is None or shot.time is None:
        return False
    if anchor.phash is None or shot.phash is None:
        return False
    if int(anchor.phash - shot.phash) > max_distance:
        return False
    if _same_burst(previous, shot):
        return True  # the camera knows better than the clock
    return shot.time - previous.time <= gap and shot.time - anchor.time <= max_span
