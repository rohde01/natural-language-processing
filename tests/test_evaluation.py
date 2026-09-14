"""Answerability metrics against hand-computed values."""

from __future__ import annotations

import math

import pandas as pd

from nlpproj.evaluation import (
    ANSWERABILITY_COLUMNS,
    answerability_report,
    answerability_scores,
    answerability_table_latex,
)

# 6 answerable, 2 unanswerable; predictions get 5 of the answerable and 1 of the
# unanswerable right.
Y_TRUE = [True, True, True, True, True, True, False, False]
Y_PRED = [True, True, True, True, True, False, True, False]


def test_scores_by_hand() -> None:
    s = answerability_scores(Y_TRUE, Y_PRED)
    assert s["n"] == 8
    assert math.isclose(s["accuracy"], 6 / 8)
    # Answerable: TP=5, FP=1, FN=1 -> P=5/6, R=5/6, F1=5/6
    assert math.isclose(s["ans_precision"], 5 / 6)
    assert math.isclose(s["ans_recall"], 5 / 6)
    assert math.isclose(s["ans_f1"], 5 / 6)
    # Unanswerable: TP=1, FP=1, FN=1 -> P=R=F1=1/2
    assert math.isclose(s["unans_precision"], 0.5)
    assert math.isclose(s["unans_recall"], 0.5)
    assert math.isclose(s["unans_f1"], 0.5)
    assert math.isclose(s["macro_f1"], (5 / 6 + 0.5) / 2)


def test_majority_predictor_gets_zero_unanswerable_f1_without_error() -> None:
    s = answerability_scores(Y_TRUE, [True] * 8)
    assert s["unans_precision"] == 0.0
    assert s["unans_recall"] == 0.0
    assert s["unans_f1"] == 0.0
    # Answerable F1 = 2*6/(2*6+2) = 12/14
    assert math.isclose(s["ans_f1"], 12 / 14)
    assert math.isclose(s["macro_f1"], 12 / 14 / 2)


def test_report_has_per_language_rows_with_counts() -> None:
    langs = ["ar", "ar", "ko", "ko", "te", "te", "ar", "te"]
    report = answerability_report(Y_TRUE, Y_PRED, langs)
    assert list(report.columns) == list(ANSWERABILITY_COLUMNS)
    assert report["lang"].tolist() == ["ar", "ko", "te", "all"]
    assert report.set_index("lang")["n"].to_dict() == {"ar": 3, "ko": 2, "te": 3, "all": 8}
    assert math.isclose(report.set_index("lang").loc["ko", "accuracy"], 1.0)


def test_report_handles_missing_language_without_crashing() -> None:
    report = answerability_report([True, False], [True, True], ["ar", "ar"])
    te_row = report.set_index("lang").loc["te"]
    assert te_row["n"] == 0
    assert pd.isna(te_row["macro_f1"])


def test_latex_table_mentions_every_model_and_language() -> None:
    langs = ["ar", "ar", "ko", "ko", "te", "te", "ar", "te"]
    report = answerability_report(Y_TRUE, Y_PRED, langs)
    tex = answerability_table_latex({"Majority": report, "Rule": report})
    assert tex.count("Arabic") == 2
    assert "Majority" in tex and "Rule" in tex
    assert tex.startswith("% GENERATED")
    assert tex.rstrip().endswith(r"\end{tabular}")
