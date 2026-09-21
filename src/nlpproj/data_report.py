"""Part 2 data report: counts, lengths, missing values, duplicates, top tokens, offsets.

Everything here takes pandas frames of the shape produced by
:func:`nlpproj.data.load_frames` (one row per example, columns as in the dataset plus
``split``) so that it can be tested on hand-made frames without network access.

The items follow the project description, Week 36, item by item:

1. number of examples, answerable/unanswerable proportions, median and interquartile
   range of tokenised question and context lengths, missing values and exact duplicate
   question--context pairs -- per language and split, plus overall;
2. the five most common question tokens per language, from the training questions,
   with an English gloss and an explanation of the tokenisation;
3. programmatic verification that every answerable item's ``answer`` equals the
   context substring starting at ``answer_start`` -- number checked and failures.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nlpproj.data import LANG_NAMES, LANGS, SPLITS
from nlpproj.tokenization import is_punctuation, word_tokenize

Tokenizer = Callable[[str], Sequence[object]]

TEXT_FIELDS = ("question", "context", "answer")


# --------------------------------------------------------------------------------------
# Item 1: counts, proportions, lengths, missing values, duplicates
# --------------------------------------------------------------------------------------


def _median_iqr(lengths: pd.Series) -> tuple[float, float, float]:
    if lengths.empty:
        return (float("nan"),) * 3
    q1, median, q3 = np.percentile(lengths, [25, 50, 75])
    return float(median), float(q1), float(q3)


def missing_values(frame: pd.DataFrame) -> dict[str, int]:
    """Count ``None``/empty-string cells per text field.

    ``answer`` is counted only over answerable rows, because an empty answer is the
    expected value for an unanswerable example rather than a missing one.
    ``answer_inlang`` is reported separately: it is sparse by design and is not part
    of the core task.
    """
    counts: dict[str, int] = {}
    for field in ("question", "context"):
        values = frame[field]
        counts[field] = int((values.isna() | (values.astype(str).str.strip() == "")).sum())
    answerable = frame[frame["answerable"].astype(bool)]
    answers = answerable["answer"]
    counts["answer"] = int((answers.isna() | (answers.astype(str) == "")).sum())
    counts["answer_inlang_present"] = int(frame["answer_inlang"].notna().sum())
    return counts


def duplicate_pairs(frame: pd.DataFrame) -> int:
    """Number of *extra* copies of an exact (question, context) pair.

    A pair occurring three times counts as two duplicates.
    """
    pairs = frame.groupby(["question", "context"], sort=False).size()
    return int((pairs - 1).clip(lower=0).sum())


def unanswerable_with_answer_text(frame: pd.DataFrame) -> int:
    """Unanswerable rows whose ``answer`` field is nevertheless non-empty.

    This happens in the released data: the original gold answer is kept even when the
    supplied context does not support it. Such rows are still unanswerable for every
    task in this project; the field is reported here so the quirk is visible.
    """
    unanswerable = frame[~frame["answerable"].astype(bool)]
    answers = unanswerable["answer"].fillna("").astype(str)
    return int((answers != "").sum())


def unanswerable_polar_no(frame: pd.DataFrame) -> int:
    """Unanswerable rows whose retained gold answer is the word ``no``.

    These are yes/no questions from TyDi QA whose answer was "no": there is no span to
    extract, so the reading-comprehension version marks them unanswerable. They are
    one of the two mechanisms behind unanswerability in this data; the other is a
    gold answer that the supplied passage does not support (see
    :func:`unanswerable_with_answer_text` minus this count).
    """
    unanswerable = frame[~frame["answerable"].astype(bool)]
    answers = unanswerable["answer"].fillna("").astype(str).str.strip().str.casefold()
    return int((answers == "no").sum())


@dataclass(frozen=True)
class LengthStats:
    median: float
    q1: float
    q3: float

    def fmt(self) -> str:
        return f"{self.median:.0f} [{self.q1:.0f}--{self.q3:.0f}]"


def split_language_stats(
    frames: dict[str, pd.DataFrame],
    *,
    word_tokenizer: Tokenizer = word_tokenize,
    subword_tokenizer: Tokenizer | None = None,
    langs: Sequence[str] = LANGS,
) -> pd.DataFrame:
    """Item 1 as one row per (split, language) plus an ``all`` row per split."""
    rows: list[dict[str, object]] = []
    for split, frame in frames.items():
        groups: list[tuple[str, pd.DataFrame]] = [
            (lang, frame[frame["lang"] == lang]) for lang in langs
        ]
        groups.append(("all", frame))
        for lang, group in groups:
            row: dict[str, object] = {"split": split, "lang": lang, "n": len(group)}
            n_ans = int(group["answerable"].astype(bool).sum())
            row["n_answerable"] = n_ans
            row["n_unanswerable"] = len(group) - n_ans
            row["frac_answerable"] = n_ans / len(group) if len(group) else float("nan")
            q_len = group["question"].map(lambda s: len(word_tokenizer(s)))
            c_len = group["context"].map(lambda s: len(word_tokenizer(s)))
            row["q_words"] = LengthStats(*_median_iqr(q_len))
            row["c_words"] = LengthStats(*_median_iqr(c_len))
            if subword_tokenizer is not None:
                q_sub = group["question"].map(lambda s: len(subword_tokenizer(s)))
                c_sub = group["context"].map(lambda s: len(subword_tokenizer(s)))
                row["q_subwords"] = LengthStats(*_median_iqr(q_sub))
                row["c_subwords"] = LengthStats(*_median_iqr(c_sub))
            missing = missing_values(group)
            row["missing"] = missing["question"] + missing["context"] + missing["answer"]
            row["answer_inlang_present"] = missing["answer_inlang_present"]
            row["duplicate_pairs"] = duplicate_pairs(group)
            row["unanswerable_with_answer_text"] = unanswerable_with_answer_text(group)
            row["unanswerable_polar_no"] = unanswerable_polar_no(group)
            rows.append(row)
    return pd.DataFrame(rows)


def fraction_over_length(
    frame: pd.DataFrame, tokenizer: Tokenizer, limit: int, *, langs: Sequence[str] = LANGS
) -> dict[str, float]:
    """Share of examples whose question + context exceed ``limit`` tokens, per language.

    Used with the subword tokeniser of the Part 6 model to see how often a context
    will be truncated (or need a sliding window) in a 512-token input.
    """
    lengths = frame["question"].map(lambda s: len(tokenizer(s))) + frame["context"].map(
        lambda s: len(tokenizer(s))
    )
    out: dict[str, float] = {}
    for lang in langs:
        mask = frame["lang"] == lang
        out[lang] = float((lengths[mask] > limit).mean()) if mask.any() else float("nan")
    out["all"] = float((lengths > limit).mean()) if len(lengths) else float("nan")
    return out


def questions_seen_in_training(
    frames: dict[str, pd.DataFrame], *, langs: Sequence[str] = LANGS
) -> list[dict[str, object]]:
    """Validation rows whose question occurs verbatim in the training split, per language.

    No question--context pair occurs in both splits, but questions do, each paired with
    other contexts. For Telugu this is where unanswerability comes from, which a model
    that reads only the question can exploit by memorising question strings. Reported per
    language, plus ``all``:

    * validation rows and distinct questions, and how many of each reuse a training
      question; how many of the reused rows are unanswerable, out of all unanswerable
      validation rows; the answerable share of the other rows;
    * the reused questions' training rows, and how many of them are unanswerable, out of
      all unanswerable training rows;
    * question--context pairs found in both splits (expected: none).
    """
    train, validation = frames["train"], frames["validation"]
    pairs = set(zip(train["question"], train["context"], strict=True))
    rows: list[dict[str, object]] = []
    for lang in (*langs, "all"):
        t = train if lang == "all" else train[train["lang"] == lang]
        v = validation if lang == "all" else validation[validation["lang"] == lang]
        reused = v["question"].isin(set(t["question"]))
        v_unans = ~v["answerable"].astype(bool)
        t_reused = t["question"].isin(set(v.loc[reused, "question"]))
        t_unans = ~t["answerable"].astype(bool)
        other = v.loc[~reused, "answerable"].astype(bool)
        rows.append(
            {
                "lang": lang,
                "validation_rows": len(v),
                "validation_questions": int(v["question"].nunique()),
                "reused_rows": int(reused.sum()),
                "reused_questions": int(v.loc[reused, "question"].nunique()),
                "reused_unanswerable_rows": int((reused & v_unans).sum()),
                "validation_unanswerable_rows": int(v_unans.sum()),
                "other_rows_frac_answerable": float(other.mean()) if len(other) else float("nan"),
                "train_rows_of_reused_questions": int(t_reused.sum()),
                "train_unanswerable_rows_of_reused_questions": int((t_reused & t_unans).sum()),
                "train_unanswerable_rows": int(t_unans.sum()),
                "pairs_in_both_splits": sum(
                    pair in pairs for pair in zip(v["question"], v["context"], strict=True)
                ),
            }
        )
    return rows


# --------------------------------------------------------------------------------------
# Item 2: most common question tokens per language
# --------------------------------------------------------------------------------------


def top_question_tokens(
    frame: pd.DataFrame,
    *,
    k: int = 5,
    tokenizer: Tokenizer = word_tokenize,
    exclude_punctuation: bool = True,
    langs: Sequence[str] = LANGS,
) -> dict[str, list[tuple[str, int]]]:
    """The ``k`` most frequent question tokens per language, after case folding.

    Punctuation is excluded by default: the question mark would otherwise be the
    top token in every language and say nothing about the questions.
    """
    result: dict[str, list[tuple[str, int]]] = {}
    for lang in langs:
        counter: Counter[str] = Counter()
        for question in frame.loc[frame["lang"] == lang, "question"]:
            for token in tokenizer(question):
                token = str(token)
                if exclude_punctuation and is_punctuation(token):
                    continue
                counter[token.casefold()] += 1
        result[lang] = counter.most_common(k)
    return result


# English glosses for the tokens that come out on top of the training questions.
# Written by hand after inspecting the counts; anything not listed renders as "?"
# so that a change in the data cannot silently produce an unglossed table. Checked on
# 2026-09-14 against standard dictionary meanings; this was not a check by a speaker of
# any of the three languages. Keep them short: the report sets the three languages
# side by side in one column.
GLOSSES: dict[str, dict[str, str]] = {
    "ar": {
        "ما": "what",
        "من": "who / from",
        "متى": "when",
        "هو": "he / is",
        "هي": "she / is",
        "في": "in",
        "كم": "how many / how much",
        "أين": "where",
        "هل": "yes/no question particle",
        "أول": "first",
        "عدد": "number of",
        "التي": "which / that (fem.)",
        "الذي": "which / that (masc.)",
        "عام": "year",
        "أي": "which",
        "كان": "was",
        "تم": "was (done)",
        "على": "on",
        "اسم": "name",
    },
    "ko": {
        "무엇인가": "what is",
        "무엇인가요": "what is (polite)",
        "언제": "when",
        "누구인가": "who is",
        "누구인가요": "who is (polite)",
        "어디인가": "where is",
        "어디인가요": "where is (polite)",
        "가장": "most",
        "몇": "how many",
        "어느": "which",
        "무슨": "what (kind of)",
        "언제인가": "when is",
        "언제인가요": "when is (polite)",
        "이름은": "the name (topic)",
        "누가": "who (subject)",
        "처음": "first",
        "최초의": "the first",
        "어떤": "which / what kind of",
    },
    "te": {
        "ఏది": "which one",
        "ఎవరు": "who",
        "ఏ": "which",
        "ఎప్పుడు": "when",
        "ఎక్కడ": "where",
        "ఎన్ని": "how many",
        "ఎంత": "how much",
        "మొదటి": "first",
        "ఎవరూ": "anyone / nobody (with a negative)",
        "జిల్లా": "district",
        "భారతదేశంలో": "in India",
        "సంవత్సరంలో": "in the year",
        "ఏమిటి": "what",
        "పేరు": "name",
        "ప్రపంచంలో": "in the world",
        "గ్రామ": "village",
        "జనాభా": "population",
        "మొట్టమొదటి": "very first",
        "రాష్ట్రంలో": "in the state",
        "గ్రామంలో": "in the village",
        "ఉన్నాయి": "are there",
    },
}


def gloss(lang: str, token: str) -> str:
    return GLOSSES.get(lang, {}).get(token, "?")


# --------------------------------------------------------------------------------------
# Item 3: offset verification
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OffsetCheck:
    checked: int
    failures: tuple[int, ...]  # frame indices of failing rows

    @property
    def n_failures(self) -> int:
        return len(self.failures)


def verify_offsets(frame: pd.DataFrame) -> OffsetCheck:
    """Check ``context[answer_start:answer_start + len(answer)] == answer`` for answerable rows.

    Unanswerable rows are not checked: their ``answer_start`` is ``-1`` by convention.
    """
    answerable = frame[frame["answerable"].astype(bool)]
    failures: list[int] = []
    for index, row in answerable.iterrows():
        start = int(row["answer_start"])
        answer = row["answer"]
        if not isinstance(answer, str) or start < 0:
            failures.append(int(index))
            continue
        if row["context"][start : start + len(answer)] != answer:
            failures.append(int(index))
    return OffsetCheck(checked=len(answerable), failures=tuple(failures))


# --------------------------------------------------------------------------------------
# LaTeX rendering
# --------------------------------------------------------------------------------------

GENERATED_HEADER = "% GENERATED by scripts/data_report.py -- edit the script, not this file.\n"


def _lang_label(lang: str) -> str:
    return LANG_NAMES.get(lang, lang) if lang != "all" else "All"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def stats_table_latex(
    stats: pd.DataFrame, *, length_unit: str = "words", include_all: bool = True
) -> str:
    """Render item 1 as a booktabs table body (no ``table`` environment).

    ``length_unit`` selects the ``q_words``/``c_words`` or ``q_subwords``/``c_subwords``
    columns; the caption text in the report says which one is shown. Missing values
    and duplicate pairs are not columns: in this data they are zero everywhere except
    ten Korean training duplicates, so the report states them in the text, and
    ``results/part2-data-report.json`` has them per split and language. With
    ``include_all=False`` the per-split ``all`` rows are left out: the description asks
    only for overall counts and answerable shares, which the report gives in the text.
    """
    if not include_all:
        stats = stats[stats["lang"] != "all"].reset_index(drop=True)
    q_col, c_col = f"q_{length_unit}", f"c_{length_unit}"
    lines = [
        GENERATED_HEADER,
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Split & Lang. & $n$ & Ans.\,\% & Q len & C len \\",
        r"\midrule",
    ]
    for i, row in stats.iterrows():
        first_in_split = i == 0 or stats.loc[i - 1, "split"] != row["split"]
        if first_in_split and i != 0:
            lines.append(r"\midrule")
        split_label = row["split"].replace("validation", "valid.") if first_in_split else ""
        lang = _lang_label(row["lang"])
        if row["lang"] == "all":
            lang = r"\emph{all}"
        lines.append(
            f"{split_label} & {lang} & {row['n']} & {_pct(row['frac_answerable'])} & "
            f"{row[q_col].fmt()} & {row[c_col].fmt()} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# Non-Latin tokens are wrapped in a per-script macro so that main.tex can attach a
# font with the right glyph coverage (see the font block in report/main.tex).
SCRIPT_MACROS = {"ar": r"\ar", "ko": r"\ko", "te": r"\te"}


def top_tokens_table_latex(top: dict[str, list[tuple[str, int]]]) -> str:
    """Render item 2 as a booktabs table body (no ``table`` environment).

    One block of three columns per language -- token, English gloss, count -- and one
    row per rank, most frequent first. Glosses and counts are set a size smaller than
    the tokens, which is what lets three languages fit side by side in one column of
    the ACL template. A language with fewer tokens gets empty cells.
    """
    langs = list(top)
    k = max((len(tokens) for tokens in top.values()), default=0)
    spec = "@{}" + r"@{\hskip 6pt}".join("llr" for _ in langs) + "@{}"
    header = " & ".join(rf"\multicolumn{{3}}{{c}}{{{_lang_label(lang)}}}" for lang in langs)
    lines = [
        GENERATED_HEADER,
        rf"\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for rank in range(k):
        cells: list[str] = []
        for lang in langs:
            if rank >= len(top[lang]):
                cells += ["", "", ""]
                continue
            token, count = top[lang][rank]
            macro = SCRIPT_MACROS.get(lang)
            cells += [
                f"{macro}{{{token}}}" if macro else token,
                rf"{{\scriptsize\itshape {gloss(lang, token)}}}",
                rf"{{\scriptsize {count}}}",
            ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def overall_summary(stats: pd.DataFrame) -> dict[str, dict[str, object]]:
    """The ``all`` rows as a plain dict, for the JSON dump and for prose in the report."""
    out: dict[str, dict[str, object]] = {}
    for _, row in stats[stats["lang"] == "all"].iterrows():
        out[row["split"]] = {
            "n": int(row["n"]),
            "n_answerable": int(row["n_answerable"]),
            "n_unanswerable": int(row["n_unanswerable"]),
            "frac_answerable": float(row["frac_answerable"]),
            "duplicate_pairs": int(row["duplicate_pairs"]),
            "missing": int(row["missing"]),
            "unanswerable_polar_no": int(row["unanswerable_polar_no"]),
        }
    return out


__all__ = [
    "GLOSSES",
    "LengthStats",
    "OffsetCheck",
    "SPLITS",
    "duplicate_pairs",
    "fraction_over_length",
    "gloss",
    "missing_values",
    "overall_summary",
    "questions_seen_in_training",
    "split_language_stats",
    "stats_table_latex",
    "top_question_tokens",
    "top_tokens_table_latex",
    "unanswerable_polar_no",
    "unanswerable_with_answer_text",
    "verify_offsets",
]
