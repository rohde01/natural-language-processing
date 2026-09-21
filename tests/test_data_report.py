"""Data-report functions on hand-made frames (no network, no dataset download)."""

from __future__ import annotations

import pandas as pd
import pytest

from nlpproj.data_report import (
    duplicate_pairs,
    fraction_over_length,
    gloss,
    missing_values,
    overall_summary,
    questions_seen_in_training,
    split_language_stats,
    stats_table_latex,
    top_question_tokens,
    top_tokens_table_latex,
    unanswerable_polar_no,
    unanswerable_with_answer_text,
    verify_offsets,
)


def _frame(rows: list[dict[str, object]], split: str = "train") -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame.insert(0, "split", split)
    for column in ("answer_inlang",):
        if column not in frame:
            frame[column] = None
    return frame


ROWS = [
    # Arabic, answerable, answer at character 0.
    {"question": "ما هي عاصمة فرنسا؟", "context": "Paris is the capital of France.",
     "lang": "ar", "answerable": True, "answer_start": 0, "answer": "Paris"},
    # Arabic, unanswerable, but the released data keeps an answer string.
    {"question": "متى تأسست باريس؟", "context": "Paris is the capital of France.",
     "lang": "ar", "answerable": False, "answer_start": -1, "answer": "3rd century BC"},
    # Korean, answerable, multi-token answer.
    {"question": "프랑스의 수도는 어디인가요?", "context": "The capital city is Paris, France.",
     "lang": "ko", "answerable": True, "answer_start": 20, "answer": "Paris, France"},
    # Telugu, answerable -- and an exact duplicate of itself below.
    {"question": "ఫ్రాన్స్ రాజధాని ఏది?", "context": "Paris is the capital of France.",
     "lang": "te", "answerable": True, "answer_start": 0, "answer": "Paris"},
    {"question": "ఫ్రాన్స్ రాజధాని ఏది?", "context": "Paris is the capital of France.",
     "lang": "te", "answerable": True, "answer_start": 0, "answer": "Paris"},
    # Telugu, unanswerable with an empty answer.
    {"question": "ఫ్రాన్స్ జనాభా ఎంత?", "context": "Paris is the capital of France.",
     "lang": "te", "answerable": False, "answer_start": -1, "answer": ""},
]  # fmt: skip


def test_verify_offsets_counts_answerable_only_and_reports_failures() -> None:
    frame = _frame(ROWS)
    check = verify_offsets(frame)
    assert check.checked == 4
    assert check.failures == ()

    broken = frame.copy()
    broken.loc[2, "answer_start"] = 19  # off by one
    check = verify_offsets(broken)
    assert check.checked == 4
    assert check.failures == (2,)
    assert check.n_failures == 1


def test_duplicate_pairs_counts_extra_copies() -> None:
    frame = _frame(ROWS)
    assert duplicate_pairs(frame) == 1
    tripled = pd.concat([frame, frame.iloc[[3]]], ignore_index=True)
    assert duplicate_pairs(tripled) == 2
    # Same context, different question: not a duplicate pair.
    assert duplicate_pairs(frame.iloc[[0, 1]]) == 0


def test_missing_values_and_answer_text_quirk() -> None:
    frame = _frame(ROWS)
    missing = missing_values(frame)
    assert missing == {"question": 0, "context": 0, "answer": 0, "answer_inlang_present": 0}
    assert unanswerable_with_answer_text(frame) == 1
    assert unanswerable_polar_no(frame) == 0
    frame.loc[1, "answer"] = "No"
    assert unanswerable_polar_no(frame) == 1

    frame.loc[0, "question"] = "  "
    frame.loc[3, "answer"] = ""
    frame.loc[1, "answer_inlang"] = "القرن الثالث قبل الميلاد"
    missing = missing_values(frame)
    assert missing["question"] == 1
    assert missing["answer"] == 1
    assert missing["answer_inlang_present"] == 1


def test_split_language_stats_rows_and_lengths() -> None:
    frames = {"train": _frame(ROWS), "validation": _frame(ROWS[:3], split="validation")}
    stats = split_language_stats(frames, subword_tokenizer=str.split)
    assert stats["split"].tolist() == ["train"] * 4 + ["validation"] * 4
    assert stats["lang"].tolist() == ["ar", "ko", "te", "all"] * 2
    train_all = stats.iloc[3]
    assert train_all["n"] == 6
    assert train_all["n_answerable"] == 4
    assert train_all["frac_answerable"] == pytest.approx(4 / 6)
    assert train_all["duplicate_pairs"] == 1
    assert train_all["unanswerable_with_answer_text"] == 1
    # "Paris is the capital of France." -> 7 word tokens, 6 whitespace tokens.
    train_ar = stats.iloc[0]
    assert train_ar["c_words"].median == 7
    assert train_ar["c_subwords"].median == 6
    # Two Arabic questions with 5 and 4 tokens.
    assert train_ar["q_words"].median == 4.5
    assert train_ar["c_words"].fmt() == "7 [7--7]"


def test_top_question_tokens_excludes_punctuation_and_casefolds() -> None:
    frame = _frame(ROWS)
    frame.loc[0, "question"] = "ما هي عاصمة فرنسا؟ NASA nasa"
    top = top_question_tokens(frame, k=3)
    assert set(top) == {"ar", "ko", "te"}
    assert "?" not in dict(top["te"])
    assert dict(top["ar"])["nasa"] == 2
    assert top["te"][0] == ("ఫ్రాన్స్", 3)


def test_glosses_and_latex_rendering() -> None:
    assert gloss("te", "ఏది") == "which one"
    assert gloss("te", "no-such-token") == "?"
    frames = {"train": _frame(ROWS)}
    stats = split_language_stats(frames)
    tex = stats_table_latex(stats)
    assert tex.startswith("% GENERATED")
    assert "Arabic" in tex and r"\emph{all}" in tex
    assert "Miss." not in tex  # reported in the text and the JSON instead
    top_tex = top_tokens_table_latex(top_question_tokens(frames["train"]))
    assert top_tex.startswith("% GENERATED")
    assert r"\multicolumn{3}{c}{Arabic} & \multicolumn{3}{c}{Korean}" in top_tex
    assert r"\te{ఫ్రాన్స్} & {\scriptsize\itshape ?} & {\scriptsize 3}" in top_tex
    assert r"\te{ఏది} & {\scriptsize\itshape which one} & {\scriptsize 2}" in top_tex
    rows = [line for line in top_tex.splitlines() if line.startswith(r"\ar{")]
    assert len(rows) == 5  # one row per rank, most frequent first
    assert rows[0].startswith(r"\ar{ما} & ")
    # The Korean question has three tokens, so ranks 4 and 5 leave its block empty.
    assert " &  &  &  & " in rows[3] and " &  &  &  & " in rows[4]
    summary = overall_summary(stats)
    assert summary["train"]["n"] == 6


def test_stats_table_can_render_subword_lengths() -> None:
    frames = {"train": _frame(ROWS)}
    stats = split_language_stats(frames, subword_tokenizer=str.split)
    assert "6 [6--6]" in stats_table_latex(stats, length_unit="subwords")


def test_stats_table_can_leave_out_the_overall_rows() -> None:
    frames = {"train": _frame(ROWS), "validation": _frame(ROWS[:3], split="validation")}
    stats = split_language_stats(frames)
    full = stats_table_latex(stats)
    short = stats_table_latex(stats, include_all=False)
    assert full.count(r"\emph{all}") == 2 and r"\emph{all}" not in short
    # One rule between the two splits in both, and the validation block is labelled.
    for tex in (full, short):
        assert tex.count(r"\midrule") == 2
        assert "valid. & Arabic & 2 & " in tex


def test_fraction_over_length() -> None:
    frame = _frame(ROWS)
    # Whitespace tokens: every question + context is well under 100 and over 5.
    assert fraction_over_length(frame, str.split, 100) == {"ar": 0, "ko": 0, "te": 0, "all": 0}
    assert fraction_over_length(frame, str.split, 5) == {"ar": 1, "ko": 1, "te": 1, "all": 1}


def test_questions_seen_in_training_counts_reuse_with_other_contexts() -> None:
    train = _frame(ROWS)
    # The Telugu training question comes back in validation with another context and
    # unanswerable; the Korean one comes back with its own context (a shared pair).
    reused = {
        **ROWS[3],
        "context": "Lyon is a city in France.",
        "answerable": False,
        "answer_start": -1,
    }
    new = {**ROWS[0], "question": "ما هي عاصمة ألمانيا؟", "answerable": True}
    validation = _frame([reused, reused, ROWS[2], new], split="validation")
    rows = {
        r["lang"]: r for r in questions_seen_in_training({"train": train, "validation": validation})
    }
    assert rows["te"]["validation_rows"] == 2
    assert rows["te"]["validation_questions"] == 1
    assert rows["te"]["reused_rows"] == 2
    assert rows["te"]["reused_questions"] == 1
    assert rows["te"]["reused_unanswerable_rows"] == 2
    assert rows["te"]["train_rows_of_reused_questions"] == 2  # the duplicated training row
    assert rows["te"]["train_unanswerable_rows_of_reused_questions"] == 0
    assert rows["ar"]["reused_rows"] == 0
    assert rows["ar"]["other_rows_frac_answerable"] == 1.0
    assert rows["ko"]["pairs_in_both_splits"] == 1
    assert rows["all"]["reused_rows"] == 3
    assert rows["all"]["validation_unanswerable_rows"] == 2
    assert rows["all"]["train_unanswerable_rows"] == 2
