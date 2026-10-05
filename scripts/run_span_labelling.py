#!/usr/bin/env python
"""Part 3: BIO conversion audit, span baselines and the question-conditioned labeller.

Runs the Part 3 pipeline under the shared protocol and writes

    report/tables/span-labelling.tex     validation results per language + all
    results/part3-span-labelling.json    conversion audit; baselines; model-selection
                                          grid; per-seed, mean and s.d. validation
                                          results (training split for reference);
                                          implied answerability; decoding and error
                                          diagnostics; learned question weights;
                                          training time and size; environment

Model selection uses only the validation split, as the protocol allows. Every
configuration of the grid (feature template x L2 strength) is trained with seeds 0, 1
and 2, and the one with the highest mean validation exact match is selected. Its
context-only ablation (same L2 strength, no question features) is trained with the
same seeds.

Run from the repository root (about 5 minutes on a laptop CPU):

    uv run python scripts/run_span_labelling.py

To re-render only the table from the results JSON, without training:

    uv run python scripts/run_span_labelling.py --table-only
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from nlpproj.bio import (
    BioExample,
    count_spans,
    decode_single_span,
    is_valid_bio,
    labels_to_span,
    span_to_char,
    to_bio,
)
from nlpproj.data import DATASET_ID, LANGS, SPLITS, load_frames
from nlpproj.evaluation import (
    aggregate_reports,
    answerability_report,
    span_report,
    span_table_latex,
)
from nlpproj.repro import environment_info
from nlpproj.span_baselines import AnchorOverlapBaseline, EmptySpanBaseline
from nlpproj.span_labeller import N_FEATURES, QuestionConditionedLabeller, token_category
from nlpproj.tokenization import PUNCT, char_class, word_tokenize

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "report" / "tables"
RESULTS = ROOT / "results"

SEEDS = (0, 1, 2)
ALPHAS = (1e-6, 1e-5)
TEMPLATES = {
    "question": {"use_question": True, "prev_word_conjunctions": False},
    "question+prev-word": {"use_question": True, "prev_word_conjunctions": True},
}
EPOCHS = 15
TOP_QUESTION_TOKENS = 100  # candidates per language for the learned-weight listing


@dataclass
class Split:
    name: str
    frame: pd.DataFrame
    examples: list[BioExample]

    @property
    def questions(self) -> list[str]:
        return self.frame["question"].tolist()

    @property
    def langs(self) -> list[str]:
        return self.frame["lang"].tolist()

    @property
    def tokens(self) -> list[tuple[str, ...]]:
        return [example.tokens for example in self.examples]

    @property
    def gold(self) -> list[tuple[int, int] | None]:
        return [example.span for example in self.examples]

    def labels(self) -> np.ndarray:
        return np.fromiter(
            itertools.chain.from_iterable(example.labels for example in self.examples),
            dtype=np.int8,
        )


def records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records"))


# --------------------------------------------------------------------------------------
# Conversion audit
# --------------------------------------------------------------------------------------


def conversion_audit(split: Split) -> dict[str, dict[str, int]]:
    """Per language: widened boundaries, round trips, all-O unanswerables, edge cases."""
    counts: dict[str, Counter[str]] = {lang: Counter() for lang in (*LANGS, "all")}
    for row, example in zip(split.frame.itertuples(), split.examples, strict=True):
        found: Counter[str] = Counter(n=1)
        if not row.answerable:
            found["unanswerable"] += 1
            found["unanswerable_all_outside"] += set(example.labels) <= {0}
        else:
            found["answerable"] += 1
            start, end = int(row.answer_start), int(row.answer_start) + len(row.answer)
            span = labels_to_span(example.labels)
            char_start, text = span_to_char(row.context, example.offsets, span)
            if example.aligned:
                ok = (char_start, text) == (start, row.answer)
                found["round_trip_exact" if ok else "round_trip_failures"] += 1
            else:
                found["widened"] += 1
                found["widened_start"] += example.offsets[span[0]][0] != start
                found["widened_end"] += example.offsets[span[1] - 1][1] != end
                contains = char_start <= start and char_start + len(text) >= end
                found["widened_contains_answer"] += contains
            found["answer_at_char_0"] += start == 0
            found["multi_token"] += span[1] - span[0] > 1
            before = row.context[start - 1] if start > 0 else " "
            after = row.context[end] if end < len(row.context) else " "
            found["punctuation_adjacent"] += PUNCT in (char_class(before), char_class(after))
        counts[row.lang].update(found)
        counts["all"].update(found)
    return {lang: dict(sorted(c.items())) for lang, c in counts.items()}


# --------------------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------------------


def answer_class(example: BioExample) -> str:
    category = token_category(example.tokens[example.span[0]])
    return {"year": "year", "number": "number", "numword": "number", "cap": "capitalised"}.get(
        category, "other"
    )


def in_first_sentence(example: BioExample) -> bool:
    return not any(token in {".", "!", "?"} for token in example.tokens[: example.span[0]])


def extraction_diagnostics(split: Split, log_probs: list[np.ndarray], decisions) -> dict:
    """Argmax validity, and forced-span errors on answerable examples by category."""
    argmax = [lp.argmax(axis=1) for lp in log_probs]
    out: dict[str, object] = {
        "argmax_invalid_bio": sum(not is_valid_bio(a) for a in argmax),
        "argmax_multiple_spans": sum(count_spans(a) > 1 for a in argmax),
        "argmax_empty": sum(count_spans(a) == 0 for a in argmax),
        "map_empty": sum(d.span is None for d in decisions),
        "n": len(argmax),
    }
    errors: Counter[str] = Counter()
    by_class: dict[str, Counter[str]] = {}
    by_position: dict[str, Counter[str]] = {}
    for example, decision in zip(split.examples, decisions, strict=True):
        if example.span is None:
            continue
        gold, pred = example.span, decision.best_span
        overlap = max(0, min(gold[1], pred[1]) - max(gold[0], pred[0]))
        if pred == gold:
            kind = "exact"
        elif overlap:
            kind = "boundary"
        elif token_category(example.tokens[pred[0]]) == token_category(example.tokens[gold[0]]):
            kind = "same_class_other_candidate"
        else:
            kind = "different_class"
        errors[kind] += 1
        by_class.setdefault(answer_class(example), Counter())[kind == "exact"] += 1
        position = "first_sentence" if in_first_sentence(example) else "later"
        by_position.setdefault(position, Counter())[kind == "exact"] += 1
    out["forced_span_outcomes"] = dict(errors)
    out["forced_span_em_by_answer_class"] = {
        k: {"n": c[True] + c[False], "em": c[True] / (c[True] + c[False])}
        for k, c in sorted(by_class.items())
    }
    out["forced_span_em_by_position"] = {
        k: {"n": c[True] + c[False], "em": c[True] / (c[True] + c[False])}
        for k, c in sorted(by_position.items())
    }
    return out


def frequent_question_tokens(split: Split, k: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for lang in LANGS:
        counter: Counter[str] = Counter()
        for question in split.frame.loc[split.frame["lang"] == lang, "question"]:
            counter.update(
                {t.casefold() for t in word_tokenize(question) if char_class(t[0]) != PUNCT}
            )
        out[lang] = [token for token, _ in counter.most_common(k)]
    return out


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def run_labeller(
    config: dict[str, bool],
    alpha: float,
    train: Split,
    validation: Split,
    train_features,
    validation_features,
    candidate_tokens: dict[str, list[str]],
) -> dict[str, object]:
    """Train one configuration for every seed and evaluate it."""
    runs: dict[int, dict[str, object]] = {}
    labels = train.labels()
    for seed in SEEDS:
        labeller = QuestionConditionedLabeller(
            **config, alpha=alpha, epochs=EPOCHS, seed=seed, n_features=N_FEATURES
        )
        labeller.fit_features(train_features[0], labels)
        log_probs = labeller.log_probs_from_features(*validation_features)
        decisions = [decode_single_span(lp) for lp in log_probs]
        spans = [d.span for d in decisions]
        run: dict[str, object] = {
            "train_seconds": round(labeller.train_seconds, 1),
            "validation": span_report(validation.gold, spans, validation.langs),
            "validation_forced_span": span_report(
                validation.gold, [d.best_span for d in decisions], validation.langs
            ),
            "implied_answerability": answerability_report(
                [g is not None for g in validation.gold],
                [s is not None for s in spans],
                validation.langs,
            ),
            "diagnostics": extraction_diagnostics(validation, log_probs, decisions),
        }
        if seed == SEEDS[0]:
            train_decisions = [
                decode_single_span(lp) for lp in labeller.log_probs_from_features(*train_features)
            ]
            run["train"] = span_report(train.gold, [d.span for d in train_decisions], train.langs)
            if config["use_question"]:
                run["question_weights"] = {
                    lang: [
                        {"token": t, "class": c, "weight": round(w, 2)}
                        for t, c, w in labeller.question_weights(tokens, top=8)
                    ]
                    for lang, tokens in candidate_tokens.items()
                }
        runs[seed] = run
        print(
            f"  {config} alpha={alpha:g} seed={seed}: "
            f"EM {run['validation'].iloc[-1]['em']:.3f} "
            f"tokF1 {run['validation'].iloc[-1]['tok_f1']:.3f} "
            f"({labeller.train_seconds:.0f}s)"
        )
        del labeller
    return runs


def summarise(runs: dict[int, dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key in ("validation", "validation_forced_span", "implied_answerability"):
        mean, sd = aggregate_reports([run[key] for run in runs.values()])
        out[f"{key}_mean"] = records(mean)
        out[f"{key}_sd"] = records(sd)
    first = runs[SEEDS[0]]
    out["train_seed0"] = records(first["train"])
    out["train_seconds"] = [run["train_seconds"] for run in runs.values()]
    out["per_seed"] = {
        seed: {
            "validation": records(run["validation"]),
            "diagnostics": run["diagnostics"],
        }
        for seed, run in runs.items()
    }
    if "question_weights" in first:
        out["question_weights_seed0"] = first["question_weights"]
    return out


def main() -> None:
    started = perf_counter()
    frames = load_frames(SPLITS, LANGS)
    splits = {
        name: Split(
            name,
            frame,
            [
                to_bio(r.context, bool(r.answerable), int(r.answer_start), r.answer)
                for r in frame.itertuples()
            ],
        )
        for name, frame in frames.items()
    }
    train, validation = splits["train"], splits["validation"]

    audit = {name: conversion_audit(split) for name, split in splits.items()}
    for name, by_lang in audit.items():
        failures = by_lang["all"].get("round_trip_failures", 0)
        widened_ok = by_lang["all"].get("widened_contains_answer", 0) == by_lang["all"].get(
            "widened", 0
        )
        if failures or not widened_ok:
            raise SystemExit(f"BIO conversion audit failed on {name}: {by_lang['all']}")
        print(f"BIO audit {name}: {by_lang['all']}")

    empty = EmptySpanBaseline()
    overlap = AnchorOverlapBaseline()
    baselines: dict[str, dict[str, object]] = {"empty": {}, "anchor_overlap": {}}
    for split in (train, validation):
        baselines["empty"][split.name] = records(
            span_report(split.gold, empty.predict(split.tokens), split.langs)
        )
        overlap_spans = overlap.predict(split.questions, split.tokens)
        baselines["anchor_overlap"][split.name] = records(
            span_report(split.gold, overlap_spans, split.langs)
        )
        baselines["anchor_overlap"][f"{split.name}_fired"] = sum(
            s is not None for s in overlap_spans
        )

    candidate_tokens = frequent_question_tokens(train, TOP_QUESTION_TOKENS)
    grid: dict[tuple[str, float], dict[int, dict[str, object]]] = {}
    for template, config in TEMPLATES.items():
        probe = QuestionConditionedLabeller(**config, n_features=N_FEATURES)
        t0 = perf_counter()
        train_features = probe.featurise(train.questions, train.langs, train.tokens)
        validation_features = probe.featurise(
            validation.questions, validation.langs, validation.tokens
        )
        print(f"Featurised template {template} in {perf_counter() - t0:.0f}s")
        for alpha in ALPHAS:
            grid[(template, alpha)] = run_labeller(
                config,
                alpha,
                train,
                validation,
                train_features,
                validation_features,
                candidate_tokens,
            )
        del train_features, validation_features

    def mean_em(runs: dict[int, dict[str, object]]) -> float:
        return float(np.mean([run["validation"].iloc[-1]["em"] for run in runs.values()]))

    selected_template, selected_alpha = max(grid, key=lambda key: mean_em(grid[key]))
    print(f"Selected: template={selected_template} alpha={selected_alpha:g}")

    context_config = {"use_question": False, "prev_word_conjunctions": False}
    probe = QuestionConditionedLabeller(**context_config, n_features=N_FEATURES)
    train_features = probe.featurise(train.questions, train.langs, train.tokens)
    validation_features = probe.featurise(validation.questions, validation.langs, validation.tokens)
    context_runs = run_labeller(
        context_config,
        selected_alpha,
        train,
        validation,
        train_features,
        validation_features,
        candidate_tokens,
    )
    del train_features, validation_features

    question_runs = grid[(selected_template, selected_alpha)]
    question_summary = summarise(question_runs)
    context_summary = summarise(context_runs)

    summary = {
        "dataset": DATASET_ID,
        "languages": list(LANGS),
        "label_units": "word tokens of nlpproj.tokenization.word_tokenize_with_offsets",
        "conversion_audit": audit,
        "baselines": baselines,
        "selection": {
            "criterion": "mean validation exact match (all languages) over seeds "
            + ", ".join(map(str, SEEDS)),
            "grid": [
                {
                    "template": template,
                    "alpha": alpha,
                    "validation_mean": records(
                        aggregate_reports([run["validation"] for run in runs.values()])[0]
                    )[-1],
                }
                for (template, alpha), runs in grid.items()
            ],
            "selected": {"template": selected_template, "alpha": selected_alpha},
        },
        "models": {
            "question_conditioned": {
                "config": {
                    **TEMPLATES[selected_template],
                    "alpha": selected_alpha,
                    "epochs": EPOCHS,
                    "n_features": N_FEATURES,
                },
                **question_summary,
            },
            "context_only": {
                "config": {
                    **context_config,
                    "alpha": selected_alpha,
                    "epochs": EPOCHS,
                    "n_features": N_FEATURES,
                },
                **context_summary,
            },
        },
        "training": {
            "n_train_examples": len(train.examples),
            "n_train_tokens": int(sum(len(e.tokens) for e in train.examples)),
            "n_validation_examples": len(validation.examples),
            "epochs": EPOCHS,
            "n_features": N_FEATURES,
            "seeds": list(SEEDS),
            "optimizer": "sklearn SGDClassifier(loss='log_loss', penalty='l2', tol=None)",
            "total_script_seconds": round(perf_counter() - started),
        },
        "environment": environment_info(),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "part3-span-labelling.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )

    write_span_table(summary)

    pd.set_option("display.width", 200)
    print("\n== Validation (mean over seeds)")
    for name, recs in (
        ("Empty", summary["baselines"]["empty"]["validation"]),
        ("Context only", summary["models"]["context_only"]["validation_mean"]),
        ("Question-conditioned", summary["models"]["question_conditioned"]["validation_mean"]),
    ):
        print(f"-- {name}")
        print(pd.DataFrame(recs).round(3).to_string(index=False))
    print(f"\nWrote {TABLES.relative_to(ROOT)}/ and {RESULTS.relative_to(ROOT)}/")


def write_span_table(summary: dict) -> None:
    """Render the report table from the results summary (the JSON is the source of truth)."""
    models = summary["models"]
    TABLES.mkdir(exist_ok=True)
    (TABLES / "span-labelling.tex").write_text(
        span_table_latex(
            [
                (
                    "Empty",
                    pd.DataFrame(summary["baselines"]["empty"]["validation"]),
                    ["tok_f1", "em"],
                ),
                (
                    r"Ctx.\ only",
                    pd.DataFrame(models["context_only"]["validation_mean"]),
                    ["tok_f1", "em"],
                ),
                (
                    "Labeller",
                    pd.DataFrame(models["question_conditioned"]["validation_mean"]),
                    ["tok_f1", "em", "em_ans", "em_unans"],
                ),
            ],
            generated_by="scripts/run_span_labelling.py",
            group_gap="5pt",  # one report column wide
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="re-render report/tables/span-labelling.tex from the existing results JSON",
    )
    if parser.parse_args().table_only:
        write_span_table(json.loads((RESULTS / "part3-span-labelling.json").read_text("utf-8")))
    else:
        main()
