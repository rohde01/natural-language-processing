"""Part 3: character answer offsets <-> BIO labels over context tokens, and decoding.

Label units
-----------
Labels are assigned to the word tokens of
:func:`nlpproj.tokenization.word_tokenize_with_offsets`, the tokeniser the data report
uses. For English contexts this splits whitespace and every punctuation character, so
an answer followed by a comma or wrapped in parentheses starts and ends on token
boundaries. The Part 3 models never see subword pieces. A subword model (Part 6)
maps its predictions back through character offsets instead.

Conversion rules
----------------
1. An example with ``answerable`` false gets ``O`` on every token. Its ``answer`` field
   is ignored: in this dataset every unanswerable row keeps a gold string (``"no"`` or
   an answer the passage does not support) with ``answer_start == -1``.
2. For an answerable example, ``context[answer_start:answer_start + len(answer)]`` must
   equal ``answer``, else :class:`ValueError`. The tokens overlapping that character
   range get ``B`` (the first) and ``I`` (the rest).
3. If an answer boundary falls inside a token (a truncated annotation such as "Narme"
   for *Narmer*, or "Egypt" inside *Egyptian*), the span is widened to whole tokens and
   the example is marked ``aligned=False``. Converting back returns the widened text.

Spans are half-open token ranges ``(start, end)``. ``None`` is the empty span: the
correct output for an unanswerable question.

Decoding
--------
:func:`decode_single_span` turns per-token log-probabilities of O, B and I into the
highest-scoring label sequence that is valid BIO and contains at most one span, i.e.
a path through the automaton ``O* (B I*)? O*``. Relative to the all-``O`` sequence, a
span ``[s, e)`` gains ``(log p_s(B) - log p_s(O)) + sum over s < k < e of
(log p_k(I) - log p_k(O))``. The best span is found with a maximum-subarray recursion
in linear time, and it is output only if its gain is positive. The search is exact, so
the beam search of Lab 2 is not needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from nlpproj.tokenization import word_tokenize_with_offsets

O, B, I = 0, 1, 2  # noqa: E741 - the conventional BIO names
LABEL_NAMES = ("O", "B", "I")

Span = tuple[int, int]


@dataclass(frozen=True)
class BioExample:
    """A context tokenised for sequence labelling, with its gold labels."""

    tokens: tuple[str, ...]
    offsets: tuple[tuple[int, int], ...]
    labels: tuple[int, ...]
    span: Span | None
    aligned: bool  # False if an answer boundary fell inside a token and was widened


def to_bio(context: str, answerable: bool, answer_start: int, answer: str) -> BioExample:
    """Convert one dataset row to BIO labels over the context tokens (rules above)."""
    tokenized = word_tokenize_with_offsets(context)
    tokens = tuple(token for token, _, _ in tokenized)
    offsets = tuple((start, end) for _, start, end in tokenized)
    if not answerable:
        return BioExample(tokens, offsets, (O,) * len(tokens), None, True)

    if not answer or answer_start < 0:
        raise ValueError(f"answerable example without an answer span: {answer_start=}")
    answer_end = answer_start + len(answer)
    if context[answer_start:answer_end] != answer:
        raise ValueError(
            f"answer {answer!r} does not match the context at {answer_start}: "
            f"{context[answer_start:answer_end]!r}"
        )
    covered = [
        k for k, (start, end) in enumerate(offsets) if start < answer_end and end > answer_start
    ]
    if not covered:
        raise ValueError(f"answer {answer!r} overlaps no token")
    span = (covered[0], covered[-1] + 1)
    aligned = offsets[covered[0]][0] == answer_start and offsets[covered[-1]][1] == answer_end
    return BioExample(tokens, offsets, tuple(span_to_labels(span, len(tokens))), span, aligned)


def span_to_labels(span: Span | None, n: int) -> list[int]:
    """Labels for ``n`` tokens with at most one span."""
    labels = [O] * n
    if span is not None:
        start, end = span
        if not 0 <= start < end <= n:
            raise ValueError(f"span {span} out of range for {n} tokens")
        labels[start] = B
        labels[start + 1 : end] = [I] * (end - start - 1)
    return labels


def is_valid_bio(labels: Sequence[int]) -> bool:
    """True if no ``I`` follows ``O`` or starts the sequence."""
    previous = O
    for label in labels:
        if label == I and previous == O:
            return False
        previous = label
    return True


def count_spans(labels: Sequence[int]) -> int:
    """Number of spans, counting an ``I`` after ``O`` as the start of a (malformed) span."""
    count = 0
    previous = O
    for label in labels:
        if label == B or (label == I and previous == O):
            count += 1
        previous = label
    return count


def repair_bio(labels: Sequence[int]) -> list[int]:
    """Lab 2's repair: an ``I`` that follows ``O`` or starts the sequence becomes ``B``."""
    repaired: list[int] = []
    for label in labels:
        if label == I and (not repaired or repaired[-1] == O):
            label = B
        repaired.append(int(label))
    return repaired


def labels_to_span(labels: Sequence[int]) -> Span | None:
    """The single span encoded by ``labels``; raises on invalid BIO or several spans."""
    if not is_valid_bio(labels):
        raise ValueError("invalid BIO: I without a preceding B or I")
    if count_spans(labels) > 1:
        raise ValueError("labels encode more than one span")
    positive = [k for k, label in enumerate(labels) if label != O]
    return (positive[0], positive[-1] + 1) if positive else None


def span_to_char(
    context: str, offsets: Sequence[tuple[int, int]], span: Span | None
) -> tuple[int, str] | None:
    """Character start and text of a token span, or ``None`` for the empty span."""
    if span is None:
        return None
    start = offsets[span[0]][0]
    end = offsets[span[1] - 1][1]
    return start, context[start:end]


@dataclass(frozen=True)
class SpanDecision:
    """Output of :func:`decode_single_span` for one context."""

    span: Span | None  # the MAP output: best_span if its gain is positive, else empty
    best_span: Span | None  # best non-empty span; None only for a context with no tokens
    gain: float  # log-score of best_span minus log-score of the all-O sequence


def decode_single_span(log_probs: np.ndarray) -> SpanDecision:
    """Exact constrained MAP decoding; ``log_probs`` has shape ``(n, 3)`` in O, B, I order."""
    scores = np.asarray(log_probs, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != 3:
        raise ValueError(f"expected shape (n, 3), got {scores.shape}")
    start_gain = scores[:, B] - scores[:, O]
    continue_gain = scores[:, I] - scores[:, O]

    best_gain = -np.inf
    best_span: Span | None = None
    running = -np.inf  # best gain of a span ending at the previous token
    running_start = 0
    for k in range(len(scores)):
        if running + continue_gain[k] > start_gain[k]:
            running += continue_gain[k]
        else:
            running, running_start = start_gain[k], k
        if running > best_gain:
            best_gain, best_span = running, (running_start, k + 1)
    span = best_span if best_gain > 0 else None
    return SpanDecision(span=span, best_span=best_span, gain=float(best_gain))
