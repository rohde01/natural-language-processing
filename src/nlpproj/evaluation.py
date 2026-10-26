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

Integrated extractive QA (SQuAD v2)
-----------------------------------
A system returns an answer string, or the empty string for *no answer*. The gold answer
of an unanswerable example is the empty string; its ``answer`` field is ignored, since
every unanswerable row of this dataset keeps a string with ``answer_start == -1``.
Exact match and token F1 are the official SQuAD v2.0 definitions (Rajpurkar et al.,
2018): both strings are lower-cased and stripped of punctuation, the articles *a*, *an*
and *the*, and extra whitespace. EM compares the normalised strings, and F1 is the
harmonic mean of token precision and recall over the normalised whitespace tokens. If
either side is empty, F1 is 1 when both are and 0 otherwise, so an unanswerable example
scores 1 on both metrics exactly when the system abstains. A gold answer that normalises
to nothing counts as no answer, as in the official script. Each example has one gold
answer. Scores are per example and averaged; ``em_ans``/``f1_ans`` average over the
answerable examples and ``em_unans`` over the unanswerable ones (on them, F1 equals
EM). Answerability is read off the output (non-empty means *answerable*) and scored with
:func:`answerability_scores`. Which examples are answerable comes from the dataset's
``answerable`` field when it is given, so that the classes are those of the answerability
tables: one Telugu validation answer, "A" (vitamin A), normalises to nothing, so SQuAD
scoring treats it as no answer, but it remains an answerable example.

A model that scores *no answer* by a number ``d`` (higher means more confident there is
no answer) returns the empty string when ``d > tau`` and its best span otherwise.
:func:`best_threshold` chooses ``tau`` on validation data by maximising the summed F1,
as the official script's ``best_f1_thresh`` does.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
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
# Integrated extractive QA (SQuAD v2)
# --------------------------------------------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCTUATION = frozenset(string.punctuation)


def normalize_answer(text: str) -> str:
    """The official SQuAD normalisation: lower case, no punctuation, articles or extra
    whitespace."""
    text = "".join(ch for ch in text.lower() if ch not in _PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", text).split())


def _answer_tokens(text: str) -> list[str]:
    return normalize_answer(text).split() if text else []


def squad_exact(gold: str, prediction: str) -> int:
    """1 if the normalised strings are equal (the empty string is *no answer*)."""
    return int(normalize_answer(gold) == normalize_answer(prediction))


def squad_f1(gold: str, prediction: str) -> float:
    """Token F1 of the normalised strings; 1 or 0 if either is empty (see module)."""
    gold_tokens, pred_tokens = _answer_tokens(gold), _answer_tokens(prediction)
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    same = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def squad_gold(answerable: Sequence[bool], answers: Sequence[str]) -> list[str]:
    """Gold answer strings keyed on ``answerable``: the empty string for unanswerable rows,
    whatever their ``answer`` field holds; an answer that normalises to nothing counts as
    no answer, as in the official script."""
    if len(answerable) != len(answers):
        raise ValueError(f"length mismatch: {len(answerable)} vs {len(answers)}")
    return [
        answer if ok and normalize_answer(answer) else ""
        for ok, answer in zip(answerable, answers, strict=True)
    ]


def squad_example_scores(
    gold: Sequence[str], predictions: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Per-example exact match and F1 of ``predictions`` against :func:`squad_gold` strings."""
    if len(gold) != len(predictions):
        raise ValueError(f"length mismatch: {len(gold)} vs {len(predictions)}")
    em = np.array([squad_exact(g, p) for g, p in zip(gold, predictions, strict=True)], float)
    f1 = np.array([squad_f1(g, p) for g, p in zip(gold, predictions, strict=True)], float)
    return em, f1


QA_COLUMNS = (
    "lang",
    "n",
    "n_ans",
    "n_unans",
    "em",
    "f1",
    "em_ans",
    "f1_ans",
    "em_unans",
    *ANSWERABILITY_COLUMNS[2:],
)

QA_METRIC_HEADERS = {
    "em": "EM",
    "f1": "F1",
    "em_ans": r"EM$_\text{a}$",
    "f1_ans": r"F1$_\text{a}$",
    "em_unans": r"EM$_\text{u}$",
    "macro_f1": "M-F1",
}


def qa_scores(
    gold: Sequence[str],
    predictions: Sequence[str],
    answerable: Sequence[bool] | None = None,
) -> dict[str, float]:
    """SQuAD-v2 EM and F1 (overall, answerable, unanswerable) and answerability scores.

    ``gold`` comes from :func:`squad_gold`. ``answerable`` gives the classes; without
    it, an empty gold string marks an unanswerable example. No examples give counts of
    0 and NaN scores.
    """
    if len(gold) != len(predictions):
        raise ValueError(f"length mismatch: {len(gold)} vs {len(predictions)}")
    if answerable is not None and len(answerable) != len(gold):
        raise ValueError(f"length mismatch: {len(answerable)} vs {len(gold)}")
    if not gold:
        return {"n": 0, "n_ans": 0, "n_unans": 0, **dict.fromkeys(QA_COLUMNS[4:], math.nan)}
    em, f1 = squad_example_scores(gold, predictions)
    if answerable is None:
        has_answer = np.array([bool(g) for g in gold])
    else:
        has_answer = np.asarray(answerable, dtype=bool)
    n_ans = int(has_answer.sum())
    n_unans = len(gold) - n_ans
    answerability = answerability_scores(has_answer, [bool(p) for p in predictions])
    del answerability["n"]
    return {
        "n": len(gold),
        "n_ans": n_ans,
        "n_unans": n_unans,
        "em": float(em.mean()),
        "f1": float(f1.mean()),
        "em_ans": float(em[has_answer].mean()) if n_ans else math.nan,
        "f1_ans": float(f1[has_answer].mean()) if n_ans else math.nan,
        "em_unans": float(em[~has_answer].mean()) if n_unans else math.nan,
        **answerability,
    }


def qa_report(
    gold: Sequence[str],
    predictions: Sequence[str],
    langs: Sequence[str],
    *,
    lang_order: Sequence[str] = LANGS,
    subsets: Mapping[str, Sequence[bool]] | None = None,
    answerable: Sequence[bool] | None = None,
) -> pd.DataFrame:
    """One row per language, then any named subset, then ``all``; columns :data:`QA_COLUMNS`.

    ``answerable`` is passed on to :func:`qa_scores`.
    """
    if not (len(gold) == len(predictions) == len(langs)):
        raise ValueError("gold, predictions and langs must have the same length")
    lang_arr = np.asarray(langs)
    masks = {lang: lang_arr == lang for lang in lang_order}
    for name, mask in (subsets or {}).items():
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != lang_arr.shape:
            raise ValueError(f"subset {name}: shape {mask.shape} vs {lang_arr.shape}")
        masks[name] = mask
    masks["all"] = np.ones(len(gold), dtype=bool)
    rows = []
    for name, mask in masks.items():
        index = np.flatnonzero(mask)
        classes = None if answerable is None else [bool(answerable[k]) for k in index]
        scores = qa_scores([gold[k] for k in index], [predictions[k] for k in index], classes)
        rows.append({"lang": name, **scores})
    return pd.DataFrame(rows, columns=QA_COLUMNS)


def apply_threshold(
    no_answer_score: Sequence[float], best_spans: Sequence[str], tau: float
) -> list[str]:
    """The empty string where ``no_answer_score > tau``, else the best span."""
    if len(no_answer_score) != len(best_spans):
        raise ValueError("no_answer_score and best_spans must have the same length")
    return ["" if d > tau else span for d, span in zip(no_answer_score, best_spans, strict=True)]


def threshold_candidates(no_answer_score: Sequence[float]) -> np.ndarray:
    """Every distinct decision: below all scores, midway between neighbours, above all."""
    values = np.unique(np.asarray(no_answer_score, dtype=float))
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.array([0.0])
    return np.concatenate([[values[0] - 1.0], (values[1:] + values[:-1]) / 2, [values[-1] + 1.0]])


def best_threshold(
    no_answer_score: Sequence[float], best_spans: Sequence[str], gold: Sequence[str]
) -> tuple[float, float]:
    """The ``tau`` that maximises mean SQuAD-v2 F1, and that F1.

    Every distinct decision is tried (:func:`threshold_candidates`). Ties go to the lower
    threshold, i.e. to more abstention, as in the official script's search.
    """
    d = np.asarray(no_answer_score, dtype=float)
    if not (len(d) == len(best_spans) == len(gold)):
        raise ValueError("no_answer_score, best_spans and gold must have the same length")
    if d.size == 0:
        raise ValueError("no examples to choose a threshold on")
    # F1 of each example if the system answers with its best span, and if it abstains.
    _, f1_answer = squad_example_scores(gold, best_spans)
    f1_abstain = np.array([float(not g) for g in gold])
    tau, total = best_threshold_from_scores(d, f1_answer, f1_abstain)
    return tau, total / d.size


def best_threshold_from_scores(
    no_answer_score: np.ndarray, f1_answer: np.ndarray, f1_abstain: np.ndarray
) -> tuple[float, float]:
    """:func:`best_threshold` from per-example F1s: the ``tau`` and the *summed* F1.

    ``f1_answer`` is each example's F1 if the system answers with its best span,
    ``f1_abstain`` its F1 if it abstains. Callers that search many subsets of the same
    examples compute these once. With no examples, the threshold is 0 and the sum 0.
    """
    d = np.asarray(no_answer_score, dtype=float)
    if d.size == 0:
        return 0.0, 0.0
    candidates = threshold_candidates(d)
    order = np.argsort(d, kind="stable")
    sorted_d = d[order]
    # Answering on the k lowest scores and abstaining on the rest, for every k.
    gain = np.concatenate([[0.0], np.cumsum(f1_answer[order] - f1_abstain[order])])
    answered = np.searchsorted(sorted_d, candidates, side="right")
    totals = f1_abstain.sum() + gain[answered]
    best = int(np.argmax(totals))  # the first maximum: the lowest threshold
    return float(candidates[best]), float(totals[best])


def cross_fitted_predictions(
    no_answer_score: Sequence[float],
    best_spans: Sequence[str],
    gold: Sequence[str],
    groups: Sequence[str],
    *,
    folds: int = 2,
    seed: int = 0,
) -> tuple[list[str], list[float]]:
    """Predictions whose threshold was chosen on the other folds only.

    Examples are split into ``folds`` folds by group (e.g. the question string, so that
    a question that recurs with several passages is never on both sides), with a fixed
    random assignment of groups. Each fold is predicted with the :func:`best_threshold`
    of the remaining folds. Returns the predictions and the threshold of each fold. This
    measures how much choosing ``tau`` on the evaluated examples flatters the score.
    """
    d = np.asarray(no_answer_score, dtype=float)
    fold_of = group_folds(groups, folds, seed)
    predictions = [""] * len(d)
    taus = []
    for fold in range(folds):
        fit = np.flatnonzero(fold_of != fold)
        tau, _ = best_threshold(d[fit], [best_spans[k] for k in fit], [gold[k] for k in fit])
        taus.append(tau)
        for k in np.flatnonzero(fold_of == fold):
            predictions[k] = "" if d[k] > tau else best_spans[k]
    return predictions, taus


def group_folds(groups: Sequence[str], folds: int, seed: int) -> np.ndarray:
    """Each example's fold, assigning whole groups at random with a fixed seed.

    The folds of :func:`cross_fitted_predictions` and :func:`cross_fitted_abstentions`;
    :mod:`nlpproj.abstention` uses the same ones.
    """
    unique = sorted(set(groups))
    assignment = dict(
        zip(unique, np.random.default_rng(seed).permutation(len(unique)) % folds, strict=True)
    )
    return np.array([assignment[g] for g in groups])


def best_macro_f1_threshold(
    abstain_score: Sequence[float], answerable: Sequence[bool]
) -> tuple[float, float]:
    """The threshold that maximises answerability macro-F1, and that macro-F1.

    The system abstains where ``abstain_score > threshold``: XLM-R's no-answer score, or a
    classifier's probability of *unanswerable*. Every distinct decision is tried
    (:func:`threshold_candidates`); ties go to the lower threshold, as in
    :func:`best_threshold`. This puts a model whose threshold serves SQuAD-v2 F1 and one
    with a fixed threshold on the same footing for comparing abstention.
    """
    score = np.asarray(abstain_score, dtype=float)
    true = np.asarray(answerable, dtype=bool)
    if score.shape != true.shape:
        raise ValueError(f"shape mismatch: {score.shape} vs {true.shape}")
    if score.size == 0:
        raise ValueError("no examples to choose a threshold on")
    candidates = threshold_candidates(score)
    values = [answerability_scores(true, ~(score > t))["macro_f1"] for t in candidates]
    best = int(np.argmax(values))  # the first maximum: the lowest threshold
    return float(candidates[best]), float(values[best])


def cross_fitted_abstentions(
    abstain_score: Sequence[float],
    answerable: Sequence[bool],
    groups: Sequence[str],
    *,
    folds: int = 2,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """Abstention decisions whose macro-F1 threshold was chosen on the other folds only.

    The folds are those of :func:`cross_fitted_predictions` for the same ``groups``,
    ``folds`` and ``seed``. Returns a boolean array (True: abstain) and each fold's
    threshold.
    """
    score = np.asarray(abstain_score, dtype=float)
    true = np.asarray(answerable, dtype=bool)
    fold_of = group_folds(groups, folds, seed)
    abstain = np.zeros(score.size, dtype=bool)
    thresholds = []
    for fold in range(folds):
        fit = fold_of != fold
        threshold, _ = best_macro_f1_threshold(score[fit], true[fit])
        thresholds.append(threshold)
        abstain[~fit] = score[~fit] > threshold
    return abstain, thresholds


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


def _cell(value: object, *, leading_zero: bool = True) -> str:
    """Two decimals, or ``--`` for a missing value (``None``, NaN or ``pd.NA``).

    Takes the raw cell: a column that is missing for every language holds ``None``
    rather than NaN, and ``float(None)`` would raise. Without ``leading_zero``, a value
    below 1 drops its leading zero (``.96``), which narrows a wide table.
    """
    if value is None or pd.isna(value):
        return "--"
    text = f"{float(value):.2f}"
    return text[1:] if not leading_zero and text.startswith("0.") else text


def grouped_table_latex(
    groups: Sequence[tuple[str, pd.DataFrame, Sequence[str]]],
    *,
    headers: dict[str, str],
    generated_by: str,
    group_gap: str = "10pt",
    leading_zero: bool = True,
) -> str:
    """Render reports as one booktabs table: a row per language, a column group per model.

    ``groups`` holds ``(model name, report, metric columns)``, and ``headers`` maps each
    metric column to its header cell. All reports must have the same per-language
    ``n``, which is printed once. ``group_gap`` is the space before each model group;
    ``leading_zero`` is passed on to the cell format.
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
            cells.extend(_cell(row[m], leading_zero=leading_zero) for m in metrics)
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
