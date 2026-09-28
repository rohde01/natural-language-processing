"""The Part 5 error sample and the error-category table of run_learned_answerability.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_learned_answerability import (  # noqa: E402
    FALSE_ABSTENTION,
    FALSE_ANSWER,
    error_sample,
    error_table_latex,
)


def frame() -> pd.DataFrame:
    # 8 Korean unanswerable rows all answered (8 false answers), 3 Telugu answerable
    # rows all abstained on (3 false abstentions), 2 correct Arabic rows.
    return pd.DataFrame(
        {
            "lang": ["ko"] * 8 + ["te"] * 3 + ["ar"] * 2,
            "answerable": [False] * 8 + [True] * 3 + [True, False],
        }
    )


def predictions() -> np.ndarray:
    return np.array([True] * 8 + [False] * 3 + [True, False])  # True = answers


def test_error_sample_caps_each_cell_and_is_reproducible() -> None:
    seen = np.zeros(13, dtype=bool)
    rows, counts = error_sample(frame(), predictions(), seen)
    assert counts["ko"][FALSE_ANSWER] == 8 and counts["te"][FALSE_ABSTENTION] == 3
    assert counts["ar"][FALSE_ANSWER] == 0 and counts["ar"][FALSE_ABSTENTION] == 0
    assert len(rows) == 5 + 3  # at most five per language and kind
    assert set(rows[5:]) == {8, 9, 10}
    assert error_sample(frame(), predictions(), seen)[0] == rows


def test_error_table_counts_categories_per_kind_and_language() -> None:
    sample = pd.DataFrame(
        {
            "row": [0, 1, 2, 8, 9],
            "lang": ["ko", "ko", "ko", "te", "te"],
            "error": [FALSE_ANSWER] * 3 + [FALSE_ABSTENTION] * 2,
        }
    )
    notes = pd.DataFrame({"row": [0, 1, 2, 8, 9], "category": ["A", "B", "A", "C", "C"]})
    counts = {
        "ar": {FALSE_ANSWER: 0, FALSE_ABSTENTION: 0},
        "ko": {FALSE_ANSWER: 8, FALSE_ABSTENTION: 0},
        "te": {FALSE_ANSWER: 0, FALSE_ABSTENTION: 3},
    }
    tex = error_table_latex(sample, notes, counts)
    assert r"\multicolumn{5}{l}{\emph{false answer}} \\" in tex
    assert "A & -- & 2 & -- & 2 \\\\" in tex
    assert "C & -- & -- & 2 & 2 \\\\" in tex
    assert tex.index("A & ") < tex.index("B & ")  # more frequent first
    assert r"\emph{inspected/errors} & 0/0 & 3/8 & 2/3 & 5/11 \\" in tex
