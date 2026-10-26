"""Part 7, extension B: alternative no-answer decisions for the integrated QA model.

The Part 6 model abstains when its no-answer score ``d`` exceeds one threshold ``tau``,
chosen on validation for SQuAD-v2 F1. Two alternatives keep the model and its spans and
change only the decision:

- **per-language thresholds** (:func:`per_language_thresholds`): one ``tau`` per question
  language, each chosen for SQuAD-v2 F1 on that language's rows. Since F1 is a mean over
  examples, this also maximises the F1 over all languages;
- **a gate** (:func:`best_gate`): abstain when ``d > tau`` *or* a second model's
  probability of *unanswerable* (the Part 5 BiLSTM's) exceeds ``theta``, with
  ``(tau, theta)`` chosen jointly for SQuAD-v2 F1. With ``theta`` above every probability
  there is no gate, and the decision is the Part 6 one.

Only thresholds are chosen on validation, as the shared protocol allows. Both are scored
cross-fitted (:func:`cross_fit`), on the folds of
:func:`nlpproj.evaluation.cross_fitted_predictions`, so that a method with three
thresholds and one with a single threshold are compared on rows none of their thresholds
was chosen on.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from nlpproj.evaluation import (
    best_threshold_from_scores,
    group_folds,
    squad_example_scores,
    threshold_candidates,
)


def example_f1s(best_spans: Sequence[str], gold: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Each example's SQuAD-v2 F1 if the system answers with its best span, and if it
    abstains."""
    _, f1_answer = squad_example_scores(gold, best_spans)
    f1_abstain = np.array([float(not g) for g in gold])
    return f1_answer, f1_abstain


def per_language_thresholds(
    no_answer_score: Sequence[float],
    best_spans: Sequence[str],
    gold: Sequence[str],
    langs: Sequence[str],
) -> dict[str, float]:
    """The SQuAD-v2 F1 threshold of each language, chosen on that language's rows only."""
    d = np.asarray(no_answer_score, dtype=float)
    lang = np.asarray(langs)
    if not (len(d) == len(best_spans) == len(gold) == len(lang)):
        raise ValueError("no_answer_score, best_spans, gold and langs must have the same length")
    f1_answer, f1_abstain = example_f1s(best_spans, gold)
    taus = {}
    for name in sorted(set(lang.tolist())):
        rows = lang == name
        taus[name], _ = best_threshold_from_scores(d[rows], f1_answer[rows], f1_abstain[rows])
    return taus


def apply_per_language(
    no_answer_score: Sequence[float],
    best_spans: Sequence[str],
    langs: Sequence[str],
    taus: dict[str, float],
) -> list[str]:
    """The empty string where ``d`` exceeds its language's threshold, else the best span."""
    missing = set(langs) - set(taus)
    if missing:
        raise ValueError(f"no threshold for {sorted(missing)}")
    return [
        "" if d > taus[lang] else span
        for d, span, lang in zip(no_answer_score, best_spans, langs, strict=True)
    ]


def best_gate(
    no_answer_score: Sequence[float],
    gate_score: Sequence[float],
    best_spans: Sequence[str],
    gold: Sequence[str],
) -> tuple[float, float, float]:
    """The ``(tau, theta)`` that maximise mean SQuAD-v2 F1, and that F1.

    The system abstains where ``gate_score > theta`` or ``no_answer_score > tau``. Every
    distinct gate is tried (:func:`nlpproj.evaluation.threshold_candidates`), from no gate
    at all (``theta`` above every score) downwards, and for each the best ``tau`` on the
    rows it lets through. Ties go to the higher ``theta`` (less gating), then, as in
    :func:`nlpproj.evaluation.best_threshold`, to the lower ``tau``.
    """
    d = np.asarray(no_answer_score, dtype=float)
    g = np.asarray(gate_score, dtype=float)
    if not (len(d) == len(g) == len(best_spans) == len(gold)):
        raise ValueError("d, gate_score, best_spans and gold must have the same length")
    if d.size == 0:
        raise ValueError("no examples to choose thresholds on")
    f1_answer, f1_abstain = example_f1s(best_spans, gold)
    best: tuple[float, float, float] | None = None
    for theta in threshold_candidates(g)[::-1]:
        gated = g > theta
        tau, through = best_threshold_from_scores(d[~gated], f1_answer[~gated], f1_abstain[~gated])
        total = f1_abstain[gated].sum() + through
        if best is None or total > best[2]:
            best = (tau, float(theta), float(total))
    tau, theta, total = best
    return tau, theta, total / d.size


def apply_gate(
    no_answer_score: Sequence[float],
    gate_score: Sequence[float],
    best_spans: Sequence[str],
    tau: float,
    theta: float,
) -> list[str]:
    """The empty string where ``gate_score > theta`` or ``d > tau``, else the best span."""
    return [
        "" if (gate > theta or d > tau) else span
        for d, gate, span in zip(no_answer_score, gate_score, best_spans, strict=True)
    ]


def cross_fit(
    choose: Callable[[np.ndarray], object],
    predict: Callable[[np.ndarray, object], list[str]],
    groups: Sequence[str],
    *,
    folds: int = 2,
    seed: int = 0,
) -> tuple[list[str], list[object]]:
    """Predictions of each fold made with the thresholds chosen on the other folds.

    ``choose(rows)`` returns the thresholds chosen on the example indices ``rows``, and
    ``predict(rows, thresholds)`` the predictions for ``rows``. The folds are those of
    :func:`nlpproj.evaluation.group_folds` for the same ``groups``, ``folds`` and
    ``seed``. Returns the predictions and each fold's thresholds.
    """
    fold_of = group_folds(groups, folds, seed)
    predictions = [""] * len(fold_of)
    chosen = []
    for fold in range(folds):
        thresholds = choose(np.flatnonzero(fold_of != fold))
        chosen.append(thresholds)
        held_out = np.flatnonzero(fold_of == fold)
        for k, prediction in zip(held_out, predict(held_out, thresholds), strict=True):
            predictions[k] = prediction
    return predictions, chosen
