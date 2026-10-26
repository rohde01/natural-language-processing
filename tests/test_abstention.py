"""Part 7 extension B: per-language thresholds and the gate, against brute force."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from nlpproj.abstention import (
    apply_gate,
    apply_per_language,
    best_gate,
    cross_fit,
    per_language_thresholds,
)
from nlpproj.evaluation import (
    apply_threshold,
    best_threshold,
    cross_fitted_predictions,
    group_folds,
    qa_scores,
    threshold_candidates,
)


def random_case(rng, n=14):
    d = np.round(rng.normal(size=n), 1)  # rounding makes ties
    gate = np.round(rng.random(n), 1)
    answers = rng.choice(["Paris", "Lyon", "the Tower"], size=n).tolist()
    gold = [a if keep else "" for a, keep in zip(answers, rng.random(n) < 0.6, strict=True)]
    spans = rng.choice(["Paris", "Lyon", "Tower", "x"], size=n).tolist()
    langs = rng.choice(["ar", "ko", "te"], size=n).tolist()
    return d, gate, spans, gold, langs


def test_per_language_thresholds_match_a_brute_force_search() -> None:
    rng = np.random.default_rng(0)
    for _ in range(10):
        d, _, spans, gold, langs = random_case(rng)
        taus = per_language_thresholds(d, spans, gold, langs)
        f1 = qa_scores(gold, apply_per_language(d, spans, langs, taus))["f1"]
        names = sorted(set(langs))
        grids = itertools.product(*(threshold_candidates(d) for _ in names))
        best = max(
            qa_scores(gold, apply_per_language(d, spans, langs, dict(zip(names, c, strict=True))))[
                "f1"
            ]
            for c in grids
        )
        assert math.isclose(f1, best)


def test_per_language_thresholds_with_one_language_are_the_global_threshold() -> None:
    rng = np.random.default_rng(1)
    d, _, spans, gold, _ = random_case(rng)
    taus = per_language_thresholds(d, spans, gold, ["te"] * len(d))
    assert taus == {"te": best_threshold(d, spans, gold)[0]}


def test_apply_per_language_needs_every_language() -> None:
    with pytest.raises(ValueError, match="no threshold"):
        apply_per_language([0.0], ["a"], ["ko"], {"ar": 0.0})


def test_best_gate_matches_a_brute_force_search() -> None:
    rng = np.random.default_rng(2)
    for _ in range(10):
        d, gate, spans, gold, _ = random_case(rng)
        tau, theta, f1 = best_gate(d, gate, spans, gold)
        assert math.isclose(f1, qa_scores(gold, apply_gate(d, gate, spans, tau, theta))["f1"])
        best = max(
            qa_scores(gold, apply_gate(d, gate, spans, t, h))["f1"]
            for t in threshold_candidates(d)
            for h in threshold_candidates(gate)
        )
        assert math.isclose(f1, best)


def test_a_useless_gate_stays_open_and_leaves_the_core_decision() -> None:
    rng = np.random.default_rng(3)
    d, _, spans, gold, _ = random_case(rng)
    gate = np.zeros(len(d))  # says nothing: every row has the same score
    tau, theta, f1 = best_gate(d, gate, spans, gold)
    core_tau, core_f1 = best_threshold(d, spans, gold)
    assert theta > 0 and math.isclose(f1, core_f1) and tau == core_tau
    assert apply_gate(d, gate, spans, tau, theta) == apply_threshold(d, spans, core_tau)


def test_a_perfect_gate_is_used() -> None:
    d = [0.0, 0.0, 0.0, 0.0]  # the QA model cannot tell the rows apart
    gold = ["a", "b", "", ""]
    spans = ["a", "b", "c", "d"]
    gate = [0.1, 0.2, 0.8, 0.9]
    tau, theta, f1 = best_gate(d, gate, spans, gold)
    assert f1 == 1.0 and 0.2 < theta < 0.8
    assert apply_gate(d, gate, spans, tau, theta) == ["a", "b", "", ""]


def test_cross_fit_uses_the_folds_of_cross_fitted_predictions() -> None:
    rng = np.random.default_rng(4)
    d, _, spans, gold, _ = random_case(rng, n=20)
    groups = [f"q{k % 7}" for k in range(20)]

    def choose(rows):
        return best_threshold(d[rows], [spans[k] for k in rows], [gold[k] for k in rows])[0]

    def predict(rows, tau):
        return apply_threshold(d[rows], [spans[k] for k in rows], tau)

    predictions, taus = cross_fit(choose, predict, groups, folds=2, seed=0)
    expected, expected_taus = cross_fitted_predictions(d, spans, gold, groups, folds=2, seed=0)
    assert predictions == expected and taus == expected_taus


def test_cross_fit_never_chooses_on_the_predicted_fold() -> None:
    groups = ["q1", "q2", "q3", "q4", "q1", "q3"]
    fold_of = group_folds(groups, 2, 0)
    seen = []

    def choose(rows):
        seen.append(set(rows.tolist()))
        return None

    def predict(rows, _):
        return ["x"] * len(rows)

    cross_fit(choose, predict, groups, folds=2, seed=0)
    for fold, rows in enumerate(seen):
        assert rows == set(np.flatnonzero(fold_of != fold).tolist())
