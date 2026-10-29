"""Part 8: paired scoring of frozen systems on the challenge set.

A system's output on one record is whether it *answered* (did not abstain), the span it
returned (span systems only) and, where it has one, a no-answer score (higher means *no
answer*). The protocol is fixed in ``docs/part8-predictions.md``:

- an answerable record is correct if the system answered it and, for a span system, the
  span is an exact match after SQuAD normalisation; an unanswerable record is correct if
  the system abstained;
- a pair is correct if both of its records are;
- a failed pair gets one primary cause, checked in the order abstention (abstained on
  the answerable question), extraction (answered it with the wrong span), alteration
  (answered the unanswerable twin);
- *direction*: the unanswerable twin has the higher no-answer score;
- *same span*: the twin got the same (normalised) span as its answerable question.

Nothing here loads a model; ``scripts/run_challenge.py`` runs the systems.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from nlpproj.evaluation import normalize_answer, squad_exact, squad_f1

ABSTENTION = "abstention"
EXTRACTION = "extraction"
ALTERATION = "alteration"
CAUSES = (ABSTENTION, EXTRACTION, ALTERATION)
ALL = "all"


@dataclass(frozen=True)
class SystemOutput:
    """One system's output on one record."""

    answered: bool
    span: str | None = None  # None for an answerability-only system
    score: float | None = None  # no-answer score, higher means no answer


@dataclass(frozen=True)
class PairResult:
    pair_id: str
    lang: str
    alteration: str | None
    answerable_correct: bool
    unanswerable_correct: bool
    cause: str | None  # None if the pair is correct
    answerable_f1: float | None  # token F1 of the answerable record (span systems)
    direction: bool | None  # twin scored higher; None without scores
    same_span: bool | None  # twin answered with the answerable record's span

    @property
    def correct(self) -> bool:
        return self.answerable_correct and self.unanswerable_correct

    def to_json(self) -> dict[str, object]:
        return {**asdict(self), "correct": self.correct}


def record_correct(record: Mapping, output: SystemOutput) -> bool:
    if not record["answerable"]:
        return not output.answered
    if not output.answered:
        return False
    return output.span is None or bool(squad_exact(record["answer"], output.span))


def pair_records(records: Sequence[Mapping]) -> list[tuple[int, int]]:
    """Indices ``(answerable, unanswerable)`` of every pair, in order of first appearance."""
    seen: dict[str, dict[bool, int]] = {}
    for k, record in enumerate(records):
        seen.setdefault(record["pair_id"], {})[bool(record["answerable"])] = k
    pairs = []
    for pair_id, members in seen.items():
        if set(members) != {True, False}:
            raise ValueError(f"pair {pair_id!r} lacks an answerable or an unanswerable record")
        pairs.append((members[True], members[False]))
    return pairs


def score_pairs(records: Sequence[Mapping], outputs: Sequence[SystemOutput]) -> list[PairResult]:
    if len(records) != len(outputs):
        raise ValueError(f"{len(records)} records but {len(outputs)} outputs")
    results = []
    for a, u in pair_records(records):
        ans, twin = outputs[a], outputs[u]
        ans_ok = record_correct(records[a], ans)
        twin_ok = record_correct(records[u], twin)
        if ans_ok and twin_ok:
            cause = None
        elif not ans.answered:
            cause = ABSTENTION
        elif not ans_ok:
            cause = EXTRACTION
        else:
            cause = ALTERATION
        has_spans = ans.span is not None
        f1 = squad_f1(records[a]["answer"], ans.span) if has_spans and ans.answered else None
        if has_spans and not ans.answered:
            f1 = 0.0
        direction = None
        if ans.score is not None and twin.score is not None:
            direction = twin.score > ans.score
        same = None
        if has_spans:
            same = bool(
                ans.answered
                and twin.answered
                and normalize_answer(ans.span or "") == normalize_answer(twin.span or "")
            )
        results.append(
            PairResult(
                pair_id=records[a]["pair_id"],
                lang=records[a]["lang"],
                alteration=records[a].get("alteration"),
                answerable_correct=ans_ok,
                unanswerable_correct=twin_ok,
                cause=cause,
                answerable_f1=f1,
                direction=direction,
                same_span=same,
            )
        )
    return results


def summarise(results: Sequence[PairResult], langs: Sequence[str]) -> list[dict[str, object]]:
    """Counts per language and over all pairs (``n`` is the number of pairs).

    ``answered`` counts answerable records the system answered (its answerable-class
    recall times ``n``); ``answerable_f1`` is the mean SQuAD token F1 over all answerable
    records, an abstention scoring 0, and None for systems without spans.
    """
    rows = []
    for lang in (*langs, ALL):
        group = [r for r in results if lang == ALL or r.lang == lang]
        directions = [r.direction for r in group if r.direction is not None]
        same = [r.same_span for r in group if r.same_span is not None]
        f1s = [r.answerable_f1 for r in group if r.answerable_f1 is not None]
        rows.append(
            {
                "lang": lang,
                "n": len(group),
                "answered": sum(r.cause != ABSTENTION for r in group),
                "answerable_correct": sum(r.answerable_correct for r in group),
                "answerable_f1": sum(f1s) / len(f1s) if f1s else None,
                "unanswerable_correct": sum(r.unanswerable_correct for r in group),
                "pairs_correct": sum(r.correct for r in group),
                **{cause: sum(r.cause == cause for r in group) for cause in CAUSES},
                "direction": sum(directions) if directions else None,
                "same_span": sum(same) if same else None,
            }
        )
    return rows


def sign_test(successes: int, n: int) -> float:
    """One-sided exact sign test: P(X >= successes) for X ~ Binomial(n, 1/2)."""
    from scipy.stats import binomtest

    return float(binomtest(successes, n, 0.5, alternative="greater").pvalue) if n else 1.0
