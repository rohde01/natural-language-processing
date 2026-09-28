"""Shared evaluation protocol (project description, Section 1).

Every model that is compared in the report goes through the functions in this
module, on the same splits. This file grows with the project: answerability now,
BIO span metrics in Part 3, SQuAD-v2 metrics in Part 6.

Answerability
-------------
Macro-averaged F1 is the unweighted mean of the answerable-class F1 and the
unanswerable-class F1. Precision, recall and F1 are reported for both classes, plus
accuracy (insufficient on its own because the classes are imbalanced) and the number
of evaluated examples, overall and per language.

BIO span labelling
------------------
Predictions and gold answers are compared as token spans (:data:`nlpproj.bio.Span`,
``None`` for the empty span), which carries the same information as a BIO sequence
with at most one span.

*Token-level answer-token F1.* Every context token of every evaluated example is one
decision: B and I are positive, O is negative. True positives, false positives and
false negatives are pooled over all examples before precision, recall and F1 are
computed, so long answers weigh more than short ones. An unanswerable example has no
positive gold token. It adds one false positive for each token the system labels B
or I, and nothing if the output is empty.

*Exact span match (EM).* An example counts as correct when the predicted token span
equals the gold span. The gold span of an unanswerable example is empty, so only an
empty prediction is correct. EM is reported over all examples and separately over the
answerable and unanswerable subsets, whose sizes are reported too.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from nlpproj.bio import Span
from nlpproj.data import LANG_NAMES, LANGS

ANSWERABILITY_COLUMNS = (
    "lang",
    "n",
    "accuracy",
    "macro_f1",
    "ans_precision",
    "ans_recall",
    "ans_f1",
    "unans_precision",
    "unans_recall",
    "unans_f1",
)


def answerability_scores(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, float]:
    """Per-class precision/recall/F1, macro-F1 and accuracy for one set of examples.

    A class that is never predicted gets precision 0 (and hence F1 0) rather than an
    error: the majority-class baseline never predicts "unanswerable", and its
    macro-F1 must reflect that. An empty set gives ``n`` 0 and NaN scores, so a
    report keeps its row for a language that has no examples.
    """
    true = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    if true.shape != pred.shape:
        raise ValueError(f"shape mismatch: {true.shape} vs {pred.shape}")
    if true.size == 0:
        return {"n": 0, **dict.fromkeys(ANSWERABILITY_COLUMNS[2:], math.nan)}
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, pred, labels=[True, False], zero_division=0
    )
    return {
        "n": int(true.size),
        "accuracy": float((true == pred).mean()),
        "macro_f1": float(f1.mean()),
        "ans_precision": float(precision[0]),
        "ans_recall": float(recall[0]),
        "ans_f1": float(f1[0]),
        "unans_precision": float(precision[1]),
        "unans_recall": float(recall[1]),
        "unans_f1": float(f1[1]),
    }


def answerability_report(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
    langs: Sequence[str],
    *,
    lang_order: Sequence[str] = LANGS,
    subsets: Mapping[str, Sequence[bool]] | None = None,
) -> pd.DataFrame:
    """One row per language plus an ``all`` row, in the column order of the protocol.

    ``subsets`` adds a row for each named boolean mask over the examples, placed after
    the languages and before ``all`` -- for example :data:`TE_UNSEEN`, the Telugu rows
    whose question does not occur in training.
    """
    true = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    lang_arr = np.asarray(langs)
    masks = {lang: lang_arr == lang for lang in lang_order}
    for name, mask in (subsets or {}).items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != true.shape:
            raise ValueError(f"subset {name}: shape {mask.shape} vs {true.shape}")
        masks[name] = mask
    masks["all"] = np.ones_like(true, dtype=bool)
    rows = [
        {"lang": name, **answerability_scores(true[mask], pred[mask])}
        for name, mask in masks.items()
    ]
    return pd.DataFrame(rows, columns=ANSWERABILITY_COLUMNS)


# --------------------------------------------------------------------------------------
# BIO span labelling
# --------------------------------------------------------------------------------------

SPAN_COLUMNS = (
    "lang",
    "n",
    "n_ans",
    "n_unans",
    "tok_precision",
    "tok_recall",
    "tok_f1",
    "em",
    "em_ans",
    "em_unans",
)

SPAN_METRIC_HEADERS = {
    "tok_precision": "P",
    "tok_recall": "R",
    "tok_f1": "F1",
    "em": "EM",
    "em_ans": r"EM$_\text{a}$",
    "em_unans": r"EM$_\text{u}$",
}


def _span_length(span: Span | None) -> int:
    return 0 if span is None else span[1] - span[0]


def _span_overlap(gold: Span | None, pred: Span | None) -> int:
    if gold is None or pred is None:
        return 0
    return max(0, min(gold[1], pred[1]) - max(gold[0], pred[0]))


def span_scores(gold: Sequence[Span | None], pred: Sequence[Span | None]) -> dict[str, float]:
    """Pooled answer-token P/R/F1 and exact span match for one set of examples.

    See the module docstring for how unanswerable examples enter each metric. A
    system that never outputs a span gets precision 0 rather than an error. EM on an
    empty subset is NaN. No examples at all (a language missing from the challenge
    set, say) gives counts of 0 and NaN scores, rather than a row of missing counts.
    """
    if len(gold) != len(pred):
        raise ValueError(f"length mismatch: {len(gold)} vs {len(pred)}")
    if not gold:
        return {"n": 0, "n_ans": 0, "n_unans": 0, **dict.fromkeys(SPAN_COLUMNS[4:], math.nan)}
    tp = fp = fn = 0
    exact_ans = exact_unans = n_ans = 0
    for g, p in zip(gold, pred, strict=True):
        g = None if g is None else (int(g[0]), int(g[1]))
        p = None if p is None else (int(p[0]), int(p[1]))
        overlap = _span_overlap(g, p)
        tp += overlap
        fp += _span_length(p) - overlap
        fn += _span_length(g) - overlap
        if g is None:
            exact_unans += p is None
        else:
            n_ans += 1
            exact_ans += g == p
    n = len(gold)
    n_unans = n - n_ans
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "n_ans": n_ans,
        "n_unans": n_unans,
        "tok_precision": precision,
        "tok_recall": recall,
        "tok_f1": f1,
        "em": (exact_ans + exact_unans) / n,
        "em_ans": exact_ans / n_ans if n_ans else math.nan,
        "em_unans": exact_unans / n_unans if n_unans else math.nan,
    }


def span_report(
    gold: Sequence[Span | None],
    pred: Sequence[Span | None],
    langs: Sequence[str],
    *,
    lang_order: Sequence[str] = LANGS,
) -> pd.DataFrame:
    """One row per language plus an ``all`` row, columns as :data:`SPAN_COLUMNS`."""
    if not (len(gold) == len(pred) == len(langs)):
        raise ValueError("gold, pred and langs must have the same length")
    rows = []
    for lang in (*lang_order, "all"):
        idx = [k for k, lg in enumerate(langs) if lang == "all" or lg == lang]
        scores = span_scores([gold[k] for k in idx], [pred[k] for k in idx])
        rows.append({"lang": lang, **scores})
    return pd.DataFrame(rows, columns=SPAN_COLUMNS)


def aggregate_reports(reports: Sequence[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and sample standard deviation of several same-shaped reports (e.g. seeds).

    Rows are matched on ``lang``. With a single report the standard deviation is NaN.
    A language without examples keeps its row, with counts of 0 and NaN scores.
    """
    if not reports:
        raise ValueError("no reports to aggregate")
    stacked = pd.concat(reports, ignore_index=True)
    order = list(dict.fromkeys(reports[0]["lang"]))
    grouped = stacked.groupby("lang", sort=False)
    mean = grouped.mean(numeric_only=True).reindex(order).reset_index()
    sd = grouped.std(ddof=1, numeric_only=True).reindex(order).reset_index()
    # Example counts are the same in every report; keep them integers.
    for column in ("n", "n_ans", "n_unans"):
        if column in mean and mean[column].notna().all() and (grouped[column].nunique() <= 1).all():
            mean[column] = mean[column].round().astype(int)
    return mean[list(reports[0].columns)], sd[list(reports[0].columns)]


# --------------------------------------------------------------------------------------
# LaTeX tables
# --------------------------------------------------------------------------------------

ANSWERABILITY_METRIC_HEADERS = {
    "accuracy": "Acc.",
    "macro_f1": "Macro-F1",
    "ans_precision": r"P$_\text{a}$",
    "ans_recall": r"R$_\text{a}$",
    "ans_f1": r"F1$_\text{a}$",
    "unans_precision": r"P$_\text{u}$",
    "unans_recall": r"R$_\text{u}$",
    "unans_f1": r"F1$_\text{u}$",
}
ANSWERABILITY_TABLE_METRICS = (
    "macro_f1",
    "ans_precision",
    "ans_recall",
    "ans_f1",
    "unans_precision",
    "unans_recall",
    "unans_f1",
)


# Report rows that are not a language. The Telugu rows whose question does not occur in
# the training split; see nlpproj.data.seen_questions.
TE_UNSEEN = "te_unseen"
ROW_LABELS = {**LANG_NAMES, "all": r"\emph{all}", TE_UNSEEN: r"\quad unseen Q"}


def _row_label(lang: str) -> str:
    return ROW_LABELS.get(lang, lang)


def _cell(value: object) -> str:
    """Two decimals, or ``--`` for a missing value (``None``, NaN or ``pd.NA``).

    Takes the raw cell: a column that is missing for every language holds ``None``
    rather than NaN, and ``float(None)`` would raise.
    """
    if value is None or pd.isna(value):
        return "--"
    return f"{float(value):.2f}"


def grouped_table_latex(
    groups: Sequence[tuple[str, pd.DataFrame, Sequence[str]]],
    *,
    headers: dict[str, str],
    generated_by: str,
    group_gap: str = "10pt",
) -> str:
    """Render reports as one booktabs table: a row per language, a column group per model.

    ``groups`` holds ``(model name, report, metric columns)``, and ``headers`` maps each
    metric column to its header cell. All reports must have the same per-language
    ``n``, which is printed once. ``group_gap`` is the space before each model group.
    """
    if not groups:
        raise ValueError("no models to render")
    first = groups[0][1].set_index("lang")
    for name, report, _ in groups[1:]:
        n = report.set_index("lang")["n"].reindex(first.index).astype(float)
        if not np.array_equal(n.to_numpy(), first["n"].astype(float).to_numpy()):
            raise ValueError(f"{name}: evaluated examples differ from {groups[0][0]}")

    colspec = "lr" + "".join(
        f"@{{\\hskip {group_gap}}}" + "r" * len(metrics) for _, _, metrics in groups
    )
    header_models, rules, header_metrics = [" & "], [], ["Lang. & $n$"]
    column = 3
    for name, _, metrics in groups:
        width = len(metrics)
        header_models.append(
            f"& \\multicolumn{{{width}}}{{c}}{{{name}}}" if width > 1 else f"& {name}"
        )
        rules.append(f"\\cmidrule(lr){{{column}-{column + width - 1}}}")
        header_metrics.extend(headers[m] for m in metrics)
        column += width

    lines = [
        f"% GENERATED by {generated_by} -- edit the script, not this file.\n",
        f"\\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " ".join(header_models).replace("  ", " ") + r" \\",
        " ".join(rules),
        " & ".join(header_metrics) + r" \\",
        r"\midrule",
    ]
    for lang in first.index:
        cells = [_row_label(lang), str(int(first.loc[lang, "n"]))]
        for _, report, metrics in groups:
            row = report.set_index("lang").loc[lang]
            cells.extend(_cell(row[m]) for m in metrics)
        if lang == "all":
            lines.append(r"\midrule")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def stacked_table_latex(
    reports: dict[str, pd.DataFrame],
    *,
    metrics: Sequence[str],
    headers: dict[str, str],
    generated_by: str,
) -> str:
    """Render reports as one booktabs table with a block of rows per model.

    Each block starts with the model's name on a row of its own, followed by a row per
    language and the ``all`` row, each with its ``n``. Unlike
    :func:`grouped_table_latex`, the width does not grow with the number of models, so
    the table fits one column of the ACL template and further models add rows.
    """
    if not reports:
        raise ValueError("no models to render")
    width = 2 + len(metrics)
    lines = [
        f"% GENERATED by {generated_by} -- edit the script, not this file.\n",
        f"\\begin{{tabular}}{{lr{'r' * len(metrics)}}}",
        r"\toprule",
        " & ".join(["Lang.", "$n$", *(headers[m] for m in metrics)]) + r" \\",
    ]
    for name, report in reports.items():
        lines += [r"\midrule", f"\\multicolumn{{{width}}}{{l}}{{\\emph{{{name}}}}} \\\\"]
        for row in report.to_dict("records"):
            cells = [_row_label(row["lang"]), str(int(row["n"])), *(_cell(row[m]) for m in metrics)]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def answerability_table_latex(reports: dict[str, pd.DataFrame], *, generated_by: str) -> str:
    """Answerability reports with a block of rows per model and a row per language.

    Columns: ``n``, macro-F1, then precision, recall and F1 of the answerable (a) and
    unanswerable (u) classes.
    """
    return stacked_table_latex(
        reports,
        metrics=ANSWERABILITY_TABLE_METRICS,
        headers=ANSWERABILITY_METRIC_HEADERS,
        generated_by=generated_by,
    )


def span_table_latex(
    groups: Sequence[tuple[str, pd.DataFrame, Sequence[str]]],
    *,
    generated_by: str,
    group_gap: str = "10pt",
) -> str:
    """Span reports with a row per language and a column group per model."""
    return grouped_table_latex(
        groups, headers=SPAN_METRIC_HEADERS, generated_by=generated_by, group_gap=group_gap
    )
