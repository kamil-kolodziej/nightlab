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
from nightlab.tools.exif import (
    EXIFTOOL,
    BurstInfo,
    burst_info,
    read_burst_info,
    read_capture_timestamp,
)
from nightlab.tools.external import version_problem
from nightlab.tools.judge_blur import sharpness_score
from nightlab.tools.ranking import group_details, present_rank_keys, rank_tuple

log = logging.getLogger(__name__)

DEFAULT_MOMENT_SECONDS = 3.0
#: Perceptual-hash distance (of 64 bits) between neighbouring frames above which they are
#: clearly different scenes.
DEFAULT_SPLIT_HASH_DISTANCE = 28
DEFAULT_MAX_SPAN_SECONDS = 10.0
#: Options of earlier versions and what they are called now.
_RENAMED_OPTIONS = {
    "gap_seconds": "moment_seconds",
    "hash_distance": "split_hash_distance",
}
DEFAULT_RANK_BY = ("eyes_open", "sharpness")


@dataclass
class SeriesShot:
    photo: JudgeInput
    time: float | None
    phash: imagehash.ImageHash | None = None
    scores: dict[str, float] = field(default_factory=dict)
    hints: list[str] = field(default_factory=list)
    burst: BurstInfo | None = None


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


class SeriesJudge:
    """Keeps the best `keep` shots of every series (a "moment") and rejects the alternatives.

    Consecutive shots (sorted by capture time) form one moment if they are at most
    `moment_seconds` apart, or if the camera recorded them as one burst. A moment lasts at most
    `max_span_seconds` from its first shot, unless all its shots are one camera burst. How the
    frames look is not compared with the first frame (a moving subject changes a lot over a
    moment); only a frame that is clearly a different scene than its neighbour (perceptual-hash
    distance above `split_hash_distance`) starts a new moment.
    """

    name = "series"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        allowed = {
            "moment_seconds",
            "split_hash_distance",
            "keep",
            "rank_by",
            "max_span_seconds",
            "use_exiftool",
        }
        errors = [
            f"option {old!r} was renamed to {new!r}"
            for old, new in _RENAMED_OPTIONS.items()
            if old in options
        ]
        errors += check_unknown_options(
            {k: v for k, v in options.items() if k not in _RENAMED_OPTIONS}, allowed
        )
        if options.get("use_exiftool", "auto") not in ("auto", "no"):
            errors.append('use_exiftool must be "auto" or "no"')
        gap = options.get("moment_seconds", DEFAULT_MOMENT_SECONDS)
        if not _is_number(gap) or gap < 0:
            errors.append(f"moment_seconds must be a number >= 0 (got {gap!r})")
        span = options.get("max_span_seconds", DEFAULT_MAX_SPAN_SECONDS)
        if not _is_number(span) or span <= 0:
            errors.append(f"max_span_seconds must be a number > 0 (got {span!r})")
        distance = options.get("split_hash_distance", DEFAULT_SPLIT_HASH_DISTANCE)
        if isinstance(distance, bool) or not isinstance(distance, int) or not 0 <= distance <= 64:
            errors.append(f"split_hash_distance must be an integer from 0 to 64 (got {distance!r})")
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
        gap = float(ctx.options.get("moment_seconds", DEFAULT_MOMENT_SECONDS))
        max_distance = int(ctx.options.get("split_hash_distance", DEFAULT_SPLIT_HASH_DISTANCE))
        max_span = float(ctx.options.get("max_span_seconds", DEFAULT_MAX_SPAN_SECONDS))
        keep = int(ctx.options.get("keep", 1))
        rank_by = tuple(ctx.options.get("rank_by", DEFAULT_RANK_BY))

        shots = [self._describe(photo) for photo in photos]
        if ctx.options.get("use_exiftool", "auto") != "no":
            sources = {s.photo.stem: _sources(s.photo) for s in shots}
            infos = read_burst_info([p for files in sources.values() for p in files])
            if shots and (problem := version_problem(EXIFTOOL)) is not None:
                # an installed but too old exiftool is skipped: say so once, not per photo
                shots[0].hints.append(f"series: camera burst information not used: {problem}")
            for shot in shots:
                shot.burst = burst_info(sources[shot.photo.stem], infos)
        series = _build_series(shots, gap, max_distance, max_span)
        verdicts: dict[str, Verdict] = {}
        series_id = 0
        for members in series:
            if len(members) < 2:
                continue
            series_id += 1
            self._rank_and_judge(members, keep, rank_by, series_id, verdicts, ctx)
        for shot in shots:
            verdicts.setdefault(shot.photo.stem, Verdict(keep=True, hints=tuple(shot.hints)))
        return verdicts

    @staticmethod
    def _describe(photo: JudgeInput) -> SeriesShot:
        """Capture time and perceptual hash of a photo (photos without a time stay alone)."""
        sources = _sources(photo)
        shot = SeriesShot(photo, None, scores=dict(photo.scores))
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

    def _rank_and_judge(
        self,
        members: list[SeriesShot],
        keep: int,
        rank_by: tuple[str, ...],
        series_id: int,
        verdicts: dict[str, Verdict],
        ctx: ToolContext,
    ) -> None:
        """Decide one series (more than one shot) and add a verdict per member."""
        keys, hint = present_rank_keys("series", rank_by, {m.photo.stem: m.scores for m in members})
        computed = False
        if not keys:
            computed = True
            keys = ["sharpness"]
            for member in members:
                member.scores["sharpness"] = _own_sharpness(member.photo)
        ranked = sorted(
            members,
            key=lambda m: (rank_tuple(m.scores, keys), m.time or 0.0, m.photo.stem),
        )
        best = ranked[0].photo.stem
        details = group_details(
            "series",
            (m.photo.stem for m in members),
            (m.photo.stem for m in ranked[:keep]),
            best,
        )
        for position, member in enumerate(ranked):
            scores = {"series_id": float(series_id), "series_size": float(len(members))}
            if computed:
                scores["sharpness"] = member.scores["sharpness"]
            hints = tuple(member.hints)
            if hint and position == 0 and len(members) > keep:
                hints += (hint,)
            if position < keep:
                verdicts[member.photo.stem] = Verdict(
                    keep=True, scores=scores, hints=hints, details=details
                )
            else:
                verdicts[member.photo.stem] = Verdict(
                    keep=False,
                    reason=f"series: alternative to {best}",
                    scores=scores,
                    hints=hints,
                    details=details,
                )


def _sources(photo: JudgeInput) -> list[Path]:
    return list(photo.source_files) or [photo.working_file]


def _same_burst(previous: SeriesShot, shot: SeriesShot) -> bool:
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


@dataclass
class _Moment:
    members: list[SeriesShot]
    #: every shot so far was recorded by the camera as following the one before it
    all_burst: bool = True


def _build_series(
    shots: list[SeriesShot], moment_seconds: float, split_distance: int, max_span: float
) -> list[list[SeriesShot]]:
    """Group the shots with a capture time into moments; the others are single-shot series."""
    timed = sorted((s for s in shots if s.time is not None), key=lambda s: (s.time, s.photo.stem))
    moments: list[_Moment] = []
    for shot in timed:
        if moments and _continues(moments[-1], shot, moment_seconds, split_distance, max_span):
            moment = moments[-1]
            moment.all_burst = moment.all_burst and _same_burst(moment.members[-1], shot)
            moment.members.append(shot)
        else:
            moments.append(_Moment([shot]))
    series = [moment.members for moment in moments]
    series.extend([s] for s in shots if s.time is None)
    return series


def _continues(
    moment: _Moment, shot: SeriesShot, moment_seconds: float, split_distance: int, max_span: float
) -> bool:
    """Does `shot` belong to `moment`?"""
    first, previous = moment.members[0], moment.members[-1]
    if first.time is None or previous.time is None or shot.time is None:
        return False
    if (
        previous.phash is not None
        and shot.phash is not None
        and int(previous.phash - shot.phash) > split_distance
    ):
        return False  # clearly a different scene; the hash only ever splits
    burst = _same_burst(previous, shot)
    if burst and moment.all_burst:
        return True  # the camera knows better than the clock
    close = burst or shot.time - previous.time <= moment_seconds
    return close and shot.time - first.time <= max_span
