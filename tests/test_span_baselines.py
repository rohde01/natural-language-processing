"""Span baselines: empty output and anchor overlap."""

from __future__ import annotations

import inspect

import pytest

from nlpproj.span_baselines import AnchorOverlapBaseline, EmptySpanBaseline, longest_true_run
from nlpproj.tokenization import word_tokenize

CONTEXT = word_tokenize(
    "In 2019 the NASA Artemis program was named ; NASA Artemis II flew in 2022 ."
)


def test_empty_baseline_always_abstains() -> None:
    assert EmptySpanBaseline().predict([CONTEXT, ["a"]]) == [None, None]


def test_longest_true_run_prefers_the_earliest_on_ties() -> None:
    assert longest_true_run([False, True, True, False, True, True]) == (1, 3)
    assert longest_true_run([True, False, True, True, True]) == (2, 5)
    assert longest_true_run([False, False]) is None
    assert longest_true_run([]) is None


def test_anchors_are_latin_words_and_digits_with_ascii_digits() -> None:
    baseline = AnchorOverlapBaseline()
    # Arabic-Indic digits are normalised; one-character tokens are too short to anchor.
    assert baseline.anchors("متى أطلقت NASA برنامج Artemis عام ٢٠١٩ A؟") == {
        "nasa",
        "artemis",
        "2019",
    }
    assert baseline.anchors("달은 자체발광하는가?") == frozenset()


def test_anchor_overlap_selects_the_longest_matching_run() -> None:
    baseline = AnchorOverlapBaseline()
    span = baseline.predict_one("NASA Artemis 프로그램은 언제 시작되었나?", CONTEXT)
    assert [CONTEXT[k] for k in range(*span)] == ["NASA", "Artemis"]
    assert baseline.predict_one("달은 자체발광하는가?", CONTEXT) is None
    assert baseline.predict_one("Apollo 프로그램은?", CONTEXT) is None


def test_baselines_cannot_receive_gold_answers() -> None:
    for method in (AnchorOverlapBaseline.predict, AnchorOverlapBaseline.predict_one):
        params = set(inspect.signature(method).parameters)
        assert not params & {"answer", "answer_start", "answers", "labels", "span"}
    with pytest.raises(ValueError):
        AnchorOverlapBaseline().predict(["q"], [])
