"""Tests for the paired challenge-set scoring (docs/part8-predictions.md)."""

from __future__ import annotations

import pytest

from nlpproj.challenge import make_pair
from nlpproj.challenge_eval import (
    ABSTENTION,
    ALTERATION,
    EXTRACTION,
    SystemOutput,
    pair_records,
    score_pairs,
    sign_test,
    summarise,
)

CONTEXT = "The bridge opened on 1 July 2000 and was renamed in 2005."


def pair(pair_id: str, lang: str = "te") -> list[dict]:
    return make_pair(
        pair_id=pair_id,
        created_by="member",
        context=CONTEXT,
        lang=lang,
        source_url="https://example.org",
        answerable_question="When did it open?",
        answer="1 July 2000",
        unanswerable_question="When did it close?",
        alteration="relation",
    )


def test_pair_records_pairs_answerable_with_unanswerable_in_any_order() -> None:
    records = [*reversed(pair("a")), *pair("b")]
    assert pair_records(records) == [(1, 0), (2, 3)]


def test_pair_records_rejects_an_incomplete_pair() -> None:
    with pytest.raises(ValueError, match="lacks"):
        pair_records(pair("a")[:1])


@pytest.mark.parametrize(
    ("answerable", "twin", "cause"),
    [
        (SystemOutput(True, "the 1 July 2000"), SystemOutput(False, ""), None),
        (SystemOutput(False, ""), SystemOutput(False, ""), ABSTENTION),
        (SystemOutput(False, ""), SystemOutput(True, "2005"), ABSTENTION),
        (SystemOutput(True, "2005"), SystemOutput(False, ""), EXTRACTION),
        (SystemOutput(True, "1 July 2000"), SystemOutput(True, "2005"), ALTERATION),
    ],
)
def test_failure_cause_follows_the_protocol_order(answerable, twin, cause) -> None:
    (result,) = score_pairs(pair("a"), [answerable, twin])
    assert result.cause == cause
    assert result.correct == (cause is None)


def test_answerability_only_systems_need_no_span() -> None:
    (result,) = score_pairs(pair("a"), [SystemOutput(True), SystemOutput(True)])
    assert result.answerable_correct and not result.unanswerable_correct
    assert result.cause == ALTERATION
    assert result.same_span is None and result.answerable_f1 is None


def test_direction_and_same_span() -> None:
    outputs = [SystemOutput(True, "1 July 2000", -3.0), SystemOutput(True, "1 July 2000.", -1.0)]
    (result,) = score_pairs(pair("a"), outputs)
    assert result.direction is True
    assert result.same_span is True
    assert result.answerable_f1 == 1.0


def test_summarise_counts_per_language_and_overall() -> None:
    records = [*pair("a", "te"), *pair("b", "ar")]
    outputs = [
        SystemOutput(True, "1 July 2000", -2.0),
        SystemOutput(False, "", 1.0),
        SystemOutput(True, "1 July 2000", -2.0),
        SystemOutput(True, "2005", -3.0),
    ]
    rows = {row["lang"]: row for row in summarise(score_pairs(records, outputs), ["te", "ar"])}
    assert rows["te"]["pairs_correct"] == 1 and rows["ar"]["pairs_correct"] == 0
    assert rows["all"] == {
        "lang": "all",
        "n": 2,
        "answered": 2,
        "answerable_correct": 2,
        "answerable_f1": 1.0,
        "unanswerable_correct": 1,
        "pairs_correct": 1,
        ABSTENTION: 0,
        EXTRACTION: 0,
        ALTERATION: 1,
        "direction": 1,
        "same_span": 0,
    }


def test_sign_test_is_one_sided() -> None:
    assert sign_test(15, 20) == pytest.approx(0.0207, abs=1e-4)
    assert sign_test(14, 20) == pytest.approx(0.0577, abs=1e-4)
    assert sign_test(0, 0) == 1.0
