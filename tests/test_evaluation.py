"""Answerability metrics against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from nlpproj.evaluation import (
    ANSWERABILITY_COLUMNS,
    SPAN_COLUMNS,
    aggregate_reports,
    answerability_report,
    answerability_scores,
    answerability_table_latex,
    span_report,
    span_scores,
    span_table_latex,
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


# --------------------------------------------------------------------------------------
# BIO span labelling
# --------------------------------------------------------------------------------------

# Five examples: an exact hit, a boundary error, a false answer on an unanswerable
# question, a correct abstention, and a missed answer.
GOLD_SPANS = [(0, 2), (3, 4), None, None, (1, 3)]
PRED_SPANS = [(0, 2), (2, 4), (0, 1), None, None]


def test_span_scores_by_hand() -> None:
    s = span_scores(GOLD_SPANS, PRED_SPANS)
    # Token counts: TP = 2 + 1 = 3; FP = 1 (boundary) + 1 (unanswerable) = 2; FN = 2 (miss).
    assert math.isclose(s["tok_precision"], 3 / 5)
    assert math.isclose(s["tok_recall"], 3 / 5)
    assert math.isclose(s["tok_f1"], 3 / 5)
    assert (s["n"], s["n_ans"], s["n_unans"]) == (5, 3, 2)
    assert math.isclose(s["em"], 2 / 5)
    assert math.isclose(s["em_ans"], 1 / 3)
    assert math.isclose(s["em_unans"], 1 / 2)


def test_empty_output_scores_zero_f1_and_em_equal_to_the_unanswerable_share() -> None:
    s = span_scores(GOLD_SPANS, [None] * 5)
    assert s["tok_precision"] == 0.0 and s["tok_recall"] == 0.0 and s["tok_f1"] == 0.0
    assert math.isclose(s["em"], 2 / 5)
    assert s["em_ans"] == 0.0 and s["em_unans"] == 1.0


def test_span_scores_subset_without_answerable_examples_has_nan_em_ans() -> None:
    s = span_scores([None, None], [None, (0, 1)])
    assert math.isnan(s["em_ans"])
    assert math.isclose(s["em_unans"], 0.5)
    assert s["tok_recall"] == 0.0


def test_span_report_rows_counts_and_length_check() -> None:
    langs = ["ar", "ko", "te", "ar", "te"]
    report = span_report(GOLD_SPANS, PRED_SPANS, langs)
    assert list(report.columns) == list(SPAN_COLUMNS)
    assert report["lang"].tolist() == ["ar", "ko", "te", "all"]
    by_lang = report.set_index("lang")
    assert by_lang["n"].to_dict() == {"ar": 2, "ko": 1, "te": 2, "all": 5}
    assert math.isclose(by_lang.loc["ar", "em"], 1.0)  # (0,2) hit and None/None
    with pytest.raises(ValueError):
        span_report(GOLD_SPANS, PRED_SPANS, langs[:-1])


def test_aggregate_reports_mean_and_sd() -> None:
    langs = ["ar", "ko", "te", "ar", "te"]
    a = span_report(GOLD_SPANS, PRED_SPANS, langs)
    b = span_report(GOLD_SPANS, [None] * 5, langs)
    mean, sd = aggregate_reports([a, b])
    assert mean["lang"].tolist() == ["ar", "ko", "te", "all"]
    all_mean = mean.set_index("lang").loc["all"]
    assert math.isclose(all_mean["tok_f1"], (3 / 5 + 0.0) / 2)
    assert math.isclose(sd.set_index("lang").loc["all", "tok_f1"], np.std([0.6, 0.0], ddof=1))


def test_span_table_latex_groups_models_and_prints_n_once() -> None:
    langs = ["ar", "ko", "te", "ar", "te"]
    report = span_report(GOLD_SPANS, PRED_SPANS, langs)
    tex = span_table_latex(
        [("Empty", report, ["em"]), ("Labeller", report, ["tok_f1", "em", "em_ans"])],
        generated_by="tests",
    )
    assert tex.startswith("% GENERATED by tests")
    assert r"\multicolumn{3}{c}{Labeller}" in tex
    assert "Arabic & 2 &" in tex
    assert tex.count("Korean") == 1
    assert "--" not in tex.split(r"\midrule")[1]  # every cell defined in this toy report
    with pytest.raises(ValueError):
        other = span_report(GOLD_SPANS[:4], PRED_SPANS[:4], langs[:4])
        span_table_latex([("A", report, ["em"]), ("B", other, ["em"])], generated_by="t")
