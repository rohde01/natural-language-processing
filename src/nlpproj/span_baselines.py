"""Part 3 span baselines: empty output and question--context anchor overlap.

Both baselines take only the question and the tokenised context. Neither receives the
gold answer text or offsets, so neither can use them.

Empty output
------------
Always predicts the empty span. It is the correct output for every unanswerable
question and wrong for every answerable one. Its token-level F1 is therefore 0, and
its exact match equals the share of unanswerable examples.

Anchor overlap
--------------
The description allows an overlap baseline that selects context tokens using only
overlap with the question and turns the best contiguous run into a span. Questions
here are in Arabic, Korean or Telugu and contexts in English, so without translation
the only tokens that can overlap are script-invariant *anchors*. Following the Part 2
rule, those are Latin-script words and digit strings of at least two characters,
case-folded, with non-ASCII digits mapped to ASCII. The longest run of context tokens
that are anchors becomes the span (the earliest run on ties); with no match the
output is empty.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from nlpproj.bio import Span
from nlpproj.tokenization import DIGIT, token_class, word_tokenize


class EmptySpanBaseline:
    """Predict the empty span for every example."""

    def predict(self, token_lists: Sequence[Sequence[str]]) -> list[Span | None]:
        return [None] * len(token_lists)


def _normalise_anchor(token: str) -> str:
    if token_class(token) == DIGIT:
        token = "".join(str(unicodedata.digit(char, char)) for char in token)
    return token.casefold()


def longest_true_run(mask: Sequence[bool]) -> Span | None:
    """Half-open range of the longest run of ``True``; the earliest on ties."""
    best: Span | None = None
    start: int | None = None
    for k, value in enumerate([*mask, False]):
        if value and start is None:
            start = k
        elif not value and start is not None:
            if best is None or k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    return best


@dataclass
class AnchorOverlapBaseline:
    """Longest contiguous run of context tokens that also occur in the question as anchors."""

    min_anchor_length: int = 2

    def anchors(self, question: str) -> frozenset[str]:
        return frozenset(
            _normalise_anchor(token)
            for token in word_tokenize(question)
            if token_class(token) in ("latin", DIGIT) and len(token) >= self.min_anchor_length
        )

    def predict_one(self, question: str, tokens: Sequence[str]) -> Span | None:
        anchors = self.anchors(question)
        if not anchors:
            return None
        return longest_true_run([_normalise_anchor(token) in anchors for token in tokens])

    def predict(
        self, questions: Sequence[str], token_lists: Sequence[Sequence[str]]
    ) -> list[Span | None]:
        if len(questions) != len(token_lists):
            raise ValueError("questions and token_lists must have the same length")
        return [
            self.predict_one(q, tokens) for q, tokens in zip(questions, token_lists, strict=True)
        ]
