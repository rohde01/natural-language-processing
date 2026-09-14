"""BIO conversion, its inverse and single-span decoding.

The project description requires automatic checks for an answer at character 0, a
multi-token answer, punctuation adjacent to an answer and an unanswerable example.
Those four come first, then the dataset quirks and the decoder.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from nlpproj.bio import (
    B,
    I,
    O,
    count_spans,
    decode_single_span,
    is_valid_bio,
    labels_to_span,
    repair_bio,
    span_to_char,
    span_to_labels,
    to_bio,
)


def round_trip(context: str, answer_start: int, answer: str) -> tuple[int, str] | None:
    example = to_bio(context, True, answer_start, answer)
    return span_to_char(context, example.offsets, labels_to_span(example.labels))


# --------------------------------------------------------------------------------------
# The four required cases
# --------------------------------------------------------------------------------------


def test_answer_at_character_zero() -> None:
    context = "Ada Lovelace wrote the first algorithm."
    example = to_bio(context, True, 0, "Ada Lovelace")
    assert example.labels[:3] == (B, I, O)
    assert example.span == (0, 2)
    assert example.aligned
    assert round_trip(context, 0, "Ada Lovelace") == (0, "Ada Lovelace")


def test_multi_token_answer() -> None:
    context = "The event was on 1 July 2000 in Rome."
    start = context.index("1 July 2000")
    example = to_bio(context, True, start, "1 July 2000")
    assert [example.tokens[k] for k in range(*example.span)] == ["1", "July", "2000"]
    assert example.labels == (O, O, O, O, B, I, I, O, O, O)
    assert round_trip(context, start, "1 July 2000") == (start, "1 July 2000")


@pytest.mark.parametrize(
    ("context", "answer", "expected_tokens"),
    [
        ("Paris is the capital of France.", "France", ["France"]),  # followed by "."
        ("Portland (1845), Oregon.", "1845", ["1845"]),  # inside "(...)," on both sides
        ('He said "Rome" twice.', "Rome", ["Rome"]),  # quotation marks
        ("It joined the U.S. Navy.", "U.S.", ["U", ".", "S", "."]),  # punctuation inside
    ],
)
def test_punctuation_adjacent_to_the_answer(
    context: str, answer: str, expected_tokens: list[str]
) -> None:
    start = context.index(answer)
    example = to_bio(context, True, start, answer)
    assert [example.tokens[k] for k in range(*example.span)] == expected_tokens
    assert example.aligned
    # The punctuation around the span stays O.
    assert example.labels[example.span[0] - 1] == O
    if example.span[1] < len(example.tokens):
        assert example.labels[example.span[1]] == O
    assert round_trip(context, start, answer) == (start, answer)


def test_unanswerable_example_is_all_outside() -> None:
    context = "Paris is the capital of France."
    example = to_bio(context, False, -1, "")
    assert set(example.labels) == {O}
    assert example.span is None
    assert labels_to_span(example.labels) is None
    assert span_to_char(context, example.offsets, example.span) is None


# --------------------------------------------------------------------------------------
# Dataset quirks
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("answer", ["no", "France"])
def test_unanswerable_rows_keep_answer_text_but_are_still_all_outside(answer: str) -> None:
    # Every unanswerable row in tydi_xor_rc keeps a gold string with answer_start -1:
    # "no" for Arabic/Korean yes/no questions, an unsupported answer for Telugu. The
    # conversion keys on ``answerable``, so neither raises nor produces a span, even
    # when the string happens to occur in the context.
    example = to_bio("Paris is the capital of France.", False, -1, answer)
    assert set(example.labels) == {O}
    assert example.span is None


def test_answer_boundary_inside_a_token_is_widened_and_flagged() -> None:
    context = "Narmer was an ancient Egyptian king."
    truncated = to_bio(context, True, 0, "Narme")  # truncated annotation
    assert truncated.span == (0, 1)
    assert not truncated.aligned
    assert span_to_char(context, truncated.offsets, truncated.span) == (0, "Narmer")

    start = context.index("Egypt")
    inside = to_bio(context, True, start, "Egypt")  # "Egypt" inside "Egyptian"
    assert [inside.tokens[k] for k in range(*inside.span)] == ["Egyptian"]
    assert not inside.aligned


def test_non_latin_script_inside_an_english_context() -> None:
    context = "Hyderabad (Telugu: హైదరాబాదు) is the capital."
    answer = "హైదరాబాదు"  # contains combining vowel signs
    start = context.index(answer)
    example = to_bio(context, True, start, answer)
    assert example.span[1] - example.span[0] == 1
    assert round_trip(context, start, answer) == (start, answer)


def test_offsets_that_do_not_match_the_context_raise() -> None:
    with pytest.raises(ValueError, match="does not match"):
        to_bio("Ada Lovelace wrote.", True, 0, "Lovelace")
    with pytest.raises(ValueError, match="without an answer span"):
        to_bio("Ada Lovelace wrote.", True, -1, "Ada")
    with pytest.raises(ValueError, match="overlaps no token"):
        to_bio("Ada  Lovelace", True, 3, " ")


# --------------------------------------------------------------------------------------
# Label sequences
# --------------------------------------------------------------------------------------


def test_labels_to_span_rejects_invalid_or_multiple_spans() -> None:
    assert labels_to_span([O, B, I, O]) == (1, 3)
    assert labels_to_span([O, O]) is None
    with pytest.raises(ValueError, match="invalid BIO"):
        labels_to_span([O, I, O])
    with pytest.raises(ValueError, match="more than one span"):
        labels_to_span([B, O, B])
    with pytest.raises(ValueError, match="more than one span"):
        labels_to_span([B, B])


def test_validity_span_count_and_repair() -> None:
    assert is_valid_bio([B, I, O, B])
    assert not is_valid_bio([I, O])
    assert not is_valid_bio([B, O, I])
    assert count_spans([I, I, O, I, B, I]) == 3
    assert repair_bio([I, I, O, I]) == [B, I, O, B]
    assert is_valid_bio(repair_bio([O, I, B, O, I, I]))


def test_span_to_labels_round_trip_and_range_check() -> None:
    assert span_to_labels((1, 4), 5) == [O, B, I, I, O]
    assert span_to_labels(None, 3) == [O, O, O]
    assert labels_to_span(span_to_labels((2, 3), 4)) == (2, 3)
    with pytest.raises(ValueError):
        span_to_labels((3, 6), 5)


# --------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------


def log_probs(rows: list[list[float]]) -> np.ndarray:
    probs = np.asarray(rows, dtype=float)
    return np.log(probs / probs.sum(axis=1, keepdims=True))


def test_decoder_returns_empty_when_outside_dominates_everywhere() -> None:
    decision = decode_single_span(log_probs([[0.9, 0.05, 0.05]] * 4))
    assert decision.span is None
    assert decision.best_span is not None
    assert decision.gain < 0


def test_decoder_finds_a_clear_span_and_never_starts_with_inside() -> None:
    rows = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.9, 0.05, 0.05]]
    assert decode_single_span(log_probs(rows)).span == (1, 3)
    # Token 0 prefers I, but a span must start with B: the best valid output starts at 1.
    rows = [[0.2, 0.1, 0.7], [0.2, 0.7, 0.1], [0.9, 0.05, 0.05]]
    assert decode_single_span(log_probs(rows)).span == (1, 2)


def brute_force_best(scores: np.ndarray) -> float:
    start_gain = scores[:, B] - scores[:, O]
    continue_gain = scores[:, I] - scores[:, O]
    n = len(scores)
    return max(
        start_gain[s] + continue_gain[s + 1 : e].sum()
        for s, e in itertools.combinations(range(n + 1), 2)
    )


def test_decoder_matches_brute_force_on_random_scores() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 9))
        scores = np.log(rng.dirichlet(np.ones(3), size=n))
        decision = decode_single_span(scores)
        expected = brute_force_best(scores)
        assert math.isclose(decision.gain, expected, rel_tol=1e-9, abs_tol=1e-9)
        start, end = decision.best_span
        realised = (scores[start, B] - scores[start, O]) + (
            scores[start + 1 : end, I] - scores[start + 1 : end, O]
        ).sum()
        assert math.isclose(realised, expected, rel_tol=1e-9, abs_tol=1e-9)
        assert (decision.span is not None) == (expected > 0)


def test_decoder_edge_shapes() -> None:
    empty = decode_single_span(np.zeros((0, 3)))
    assert empty.span is None and empty.best_span is None
    with pytest.raises(ValueError):
        decode_single_span(np.zeros((4, 2)))
