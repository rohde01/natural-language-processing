"""Part 7 extension A: the bookkeeping around translation (no model is loaded)."""

from __future__ import annotations

import pytest

from nlpproj.translation import (
    FLORES,
    batched_by_length,
    distinct_questions,
    translated_questions,
)


def test_distinct_questions_are_per_language_and_sorted() -> None:
    groups = distinct_questions(["b?", "a?", "b?", "가?"], ["ar", "ar", "ar", "ko"])
    assert groups == {"ar": ["a?", "b?"], "ko": ["가?"]}


def test_a_question_in_two_languages_is_an_error() -> None:
    with pytest.raises(ValueError, match="another language"):
        distinct_questions(["1950?", "1950?"], ["ar", "te"])


def test_batches_by_length_but_returns_input_order() -> None:
    texts = ["ccc", "a", "bb", "dddd", "e"]
    batches = []

    def upper(batch: list[str]) -> list[str]:
        batches.append(batch)
        return [t.upper() for t in batch]

    assert batched_by_length(texts, 2, upper) == ["CCC", "A", "BB", "DDDD", "E"]
    assert batches == [["a", "e"], ["bb", "ccc"], ["dddd"]]


def test_a_batch_with_missing_outputs_is_an_error() -> None:
    with pytest.raises(ValueError, match="wrong number"):
        batched_by_length(["a", "b"], 2, lambda batch: batch[:1])


def test_translated_questions_look_up_every_language() -> None:
    translations = {"ar": {"س؟": "Q1?"}, "te": {"ప్ర?": "Q2?"}}
    assert translated_questions(["ప్ర?", "س؟", "ప్ర?"], translations) == ["Q2?", "Q1?", "Q2?"]
    with pytest.raises(KeyError, match="no translation"):
        translated_questions(["무엇?"], translations)


def test_every_core_language_has_a_flores_code() -> None:
    assert set(FLORES) == {"ar", "ko", "te"}
