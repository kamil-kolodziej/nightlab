"""`vlm_series`: the local vision-language model picks the best shot of every series."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from nightlab import vlm
from nightlab.tools.base import ToolContext, Verdict, check_number
from nightlab.tools.judge_series import SeriesJudge, SeriesShot
from nightlab.tools.ranking import group_details
from nightlab.tools.vlm_base import VlmToolBase
from nightlab.vlm.images import photo_preview

PROMPT_NAME = "vlm_series"
SCHEMA_VERSION = 2
DEFAULT_GROUP_SIZE = 4
MAX_GROUP_SIZE = 6
#: Series photos are sent smaller than a single photo: several images share one context.
SERIES_PREVIEW_SIDE = 1024
#: How often shots of "another scene" are sorted again among themselves.
MAX_OTHER_DEPTH = 2


def _schema(count: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "best": {"type": "integer", "minimum": 1, "maximum": count},
            "same_scene": {"type": "boolean"},
            "also_keep": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": count},
                "maxItems": count - 1,
            },
            "reason": {"type": "string", "maxLength": 240},
        },
        "required": ["best", "same_scene", "reason"],
        "additionalProperties": False,
    }


def _check_scenes(answer: dict[str, Any]) -> list[str]:
    """`also_keep` only makes sense for different scenes and must name other photos once."""
    if answer["same_scene"]:
        return []
    listed = answer.get("also_keep") or []
    problems = []
    if answer["best"] in listed:
        problems.append("also_keep must not contain the best photo")
    if len(set(listed)) != len(listed):
        problems.append("also_keep must not name a photo twice")
    return problems


@dataclass
class _Decision:
    """What is decided for one shot of a moment."""

    shot: SeriesShot
    keep: bool
    #: the best shot of the scene this shot belongs to, and why
    best: str
    reason: str
    #: 0 for the main scene, 1 and up for the scenes found among the "others"
    scene: int


#: id of a shot that lost a question -> the shot that won it and the model's reason (the last
#: question the shot lost, which is the one that finally decided it)
_LostTo = dict[int, tuple[SeriesShot, str]]


def _beaten_by(
    shot: SeriesShot, lost_to: _LostTo, chosen: set[int], other_ids: set[int]
) -> tuple[SeriesShot | None, str]:
    """Follow the winners `shot` lost to, up to a chosen shot (None: `shot` belongs to this
    scene) or a shot the model put into another scene (that shot, and the reason it won the
    last question on the way)."""
    current = shot
    while True:
        winner, reason = lost_to[id(current)]
        if id(winner) in chosen:
            return None, reason
        if id(winner) in other_ids:
            return winner, reason
        current = winner


def _defeat(shot: SeriesShot, best: SeriesShot, lost_to: _LostTo) -> str:
    """The reason `shot` was rejected: the model's reason in the question that decided it, and
    the shot that won that question when that is not the best shot the verdict names."""
    winner, reason = lost_to[id(shot)]
    if winner is best:
        return reason
    return f"lost to {winner.photo.stem}: {reason}" if reason else f"lost to {winner.photo.stem}"


class _ModelFailed(Exception):
    """The model could not decide a question (already recorded as a fallback)."""


class VlmSeriesJudge(VlmToolBase, SeriesJudge):
    """Series grouping as `series` does; the best shot is chosen by the model.

    Series with more than `group_size` shots are decided as a tournament of groups. If the
    model cannot answer a question, the series is ranked by scores like the `series` judge.
    """

    name = "vlm_series"
    steps = frozenset({"cull"})
    accepts = frozenset({"raw", "tiff", "jpeg"})
    group = True

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        rest = {k: v for k, v in options.items() if k != "group_size"}
        errors = super().validate_options(rest)
        return errors + check_number(options, "group_size", 2, MAX_GROUP_SIZE, integer=True)

    def _rank_and_judge(
        self,
        members: list[SeriesShot],
        keep: int,
        rank_by: tuple[str, ...],
        series_id: int,
        verdicts: dict[str, Verdict],
        ctx: ToolContext,
    ) -> None:
        if len(members) <= keep:  # nothing to choose between: no question needed
            super()._rank_and_judge(members, keep, rank_by, series_id, verdicts, ctx)
            return
        group_size = int(ctx.options.get("group_size", DEFAULT_GROUP_SIZE))
        try:
            decisions = self._resolve(members, keep, group_size, ctx, 0)
        except _ModelFailed:
            super()._rank_and_judge(members, keep, rank_by, series_id, verdicts, ctx)
            return
        kept_stems = {d.shot.photo.stem for d in decisions if d.keep}
        also_kept = [d.shot.photo.stem for d in decisions if d.keep and d.scene > 0]
        for decision in decisions:
            stem = decision.shot.photo.stem
            scores = {"series_id": float(series_id), "series_size": float(len(members))}
            hints = tuple(decision.shot.hints)
            details = {
                **group_details(
                    "series", (m.photo.stem for m in members), kept_stems, decision.best
                ),
                "series": series_id,
                "reason": decision.reason,
                "same_scene": not also_kept,
                "also_kept": also_kept,
            }
            if stem in kept_stems:
                verdicts[stem] = Verdict(keep=True, scores=scores, hints=hints, details=details)
            else:
                verdicts[stem] = Verdict(
                    keep=False,
                    reason=f"vlm series: alternative to {decision.best}"
                    + (f" — {decision.reason}" if decision.reason else ""),
                    scores=scores,
                    hints=hints,
                    details=details,
                )

    def _resolve(
        self,
        members: list[SeriesShot],
        keep: int,
        group_size: int,
        ctx: ToolContext,
        depth: int,
        scene: int = 0,
    ) -> list["_Decision"]:
        """Decide `members` as one scene; the shots the model calls another scene are decided
        among themselves the same way (up to `MAX_OTHER_DEPTH` levels, then they are all kept),
        so two shots of one other scene that met different groups are not both kept."""
        order, reasons, others, lost_to = self._choose(members, keep, group_size, ctx)
        best = order[0].photo.stem
        reason = reasons[best]
        chosen = {id(m) for m in order}
        other_ids = {id(m) for m in others}
        if len(others) <= keep or depth >= MAX_OTHER_DEPTH:
            other_decisions = [_Decision(m, True, m.photo.stem, "", scene + 1) for m in others]
        else:
            other_decisions = self._resolve(others, keep, group_size, ctx, depth + 1, scene + 1)
        by_shot = {id(d.shot): d for d in other_decisions}
        decisions = []
        for m in members:
            if id(m) in other_ids:
                continue
            head, why = (None, "") if id(m) in chosen else _beaten_by(m, lost_to, chosen, other_ids)
            if head is None:  # a shot of this scene
                decisions.append(
                    _Decision(m, id(m) in chosen, best, reason, scene)
                    if id(m) in chosen
                    else _Decision(m, False, best, _defeat(m, order[0], lost_to), scene)
                )
                continue
            # it lost to a shot the model later put into another scene: it belongs there
            head_decision = by_shot[id(head)]
            if head_decision.best != head.photo.stem:
                why = head_decision.reason
            decisions.append(_Decision(m, False, head_decision.best, why, head_decision.scene))
        decisions.extend(other_decisions)
        return decisions

    def _choose(
        self, members: list[SeriesShot], keep: int, group_size: int, ctx: ToolContext
    ) -> tuple[list[SeriesShot], dict[str, str], list[SeriesShot], _LostTo]:
        """The `keep` best shots of the scene in order of preference, the model's reason for
        each, the shots it found to be other scenes (these are kept as well), and which shot
        beat each of the others in the last question it lost."""
        remaining = list(members)
        order: list[SeriesShot] = []
        reasons: dict[str, str] = {}
        others: list[SeriesShot] = []
        lost_to: _LostTo = {}
        while len(order) < keep and len(remaining) > keep - len(order):
            winner, reason, found = self._tournament(remaining, group_size, ctx, lost_to)
            order.append(winner)
            reasons[winner.photo.stem] = reason
            others.extend(found)
            gone = {id(winner), *(id(shot) for shot in found)}
            remaining = [m for m in remaining if id(m) not in gone]
        order.extend(remaining[: keep - len(order)])  # what is left fits into the free slots
        return order, reasons, others, lost_to

    def _tournament(
        self, shots: Sequence[SeriesShot], group_size: int, ctx: ToolContext, lost_to: _LostTo
    ) -> tuple[SeriesShot, str, list[SeriesShot]]:
        """Rounds of groups of at most `group_size` until one shot is left. Shots the model
        finds to be another scene drop out of the rounds and are returned separately; every
        other shot that loses is recorded in `lost_to` with the winner and the reason."""
        round_shots = list(shots)
        others: list[SeriesShot] = []
        why: dict[int, str] = {}
        while len(round_shots) > 1:
            winners: list[SeriesShot] = []
            for start in range(0, len(round_shots), group_size):
                group = round_shots[start : start + group_size]
                if len(group) == 1:
                    winners.append(group[0])
                    continue
                winner, reason, found = self._ask(group, ctx)
                why[id(winner)] = reason
                winners.append(winner)
                others.extend(found)
                dropped = {id(shot) for shot in found}
                for shot in group:
                    if shot is not winner and id(shot) not in dropped:
                        lost_to[id(shot)] = (winner, reason)
            round_shots = winners
        return round_shots[0], why.get(id(round_shots[0]), ""), others

    def _ask(
        self, group: Sequence[SeriesShot], ctx: ToolContext
    ) -> tuple[SeriesShot, str, list[SeriesShot]]:
        runtime = vlm.active_runtime()
        side = min(runtime.settings.preview_side, SERIES_PREVIEW_SIDE)
        stems = ", ".join(shot.photo.stem for shot in group)
        answer = runtime.ask(
            vlm.VlmRequest(
                photo=stems,
                tool=self.name,
                step=ctx.step,
                prompt=vlm.load_prompt(PROMPT_NAME),
                user_text=f"There are {len(group)} photographs. Which one is the best?",
                images=[photo_preview(shot.photo, side) for shot in group],
                schema=_schema(len(group)),
                schema_version=SCHEMA_VERSION,
                fallback="ranked the series by scores",
                check=_check_scenes,
            )
        )
        if answer is None:
            raise _ModelFailed
        winner = group[int(answer["best"]) - 1]
        reason = vlm.latin_text(str(answer["reason"]))
        if answer["same_scene"]:
            return winner, reason, []
        listed = answer.get("also_keep") or []
        if listed:
            found = [group[int(number) - 1] for number in listed]
        else:  # different scenes, but none named: keep them all rather than guess
            found = [shot for shot in group if shot is not winner]
        return winner, reason, found
