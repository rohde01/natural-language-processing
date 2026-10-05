#!/usr/bin/env python
"""Part 5: learned answerability classifiers under the shared protocol.

Evaluates, on the same validation split and with the same code, the Part 2 baselines
(recomputed here; both are deterministic), a logistic regression over named question,
context and interaction features (:mod:`nlpproj.answerability`) and a
question-conditioned BiLSTM over frozen XLM-R subword embeddings
(:mod:`nlpproj.recurrent`), each with a question-only ablation. Writes

    report/tables/answerability.tex          Table 3: the majority class, the polar
                                              rule, logistic regression and the BiLSTM
                                              (mean of 3 seeds), per language, Telugu
                                              rows with an unseen question, and all
    report/tables/answerability-errors.tex   categories of the inspected validation
                                              errors, from the hand annotations
    results/part5-learned-answerability.json  selection grids, per-seed and mean/s.d.
                                              results, ablations, training-split
                                              results, weights, diagnostics, per-example
                                              validation probabilities, timings and the
                                              environment
    results/part5-error-sample.csv            the sampled validation errors to inspect

Model selection uses validation only: the logistic regression's C, and the BiLSTM's
epoch (per seed), by validation macro-F1 over all languages. The positive class is
*unanswerable* and the threshold is 0.5 for both models.

The error categories are assigned by hand in ``results/part5-error-annotations.csv``
(columns ``row``, ``category``, ``gloss``, ``note``; ``row`` is the validation row in
dataset order). This script never writes that file.

Run from the repository root (about 25 minutes on a laptop CPU, almost all of it the
BiLSTM). The BiLSTM is faster on the CPU than on Apple's MPS, whose packed LSTMs are slow,
so the recorded run used ``--device cpu``:

    uv run python scripts/run_learned_answerability.py --device cpu

A quick check of the whole pipeline on a small fixed sample, which writes nothing:

    uv run python scripts/run_learned_answerability.py --smoke

To re-render both tables from the results JSON and the annotations, without training:

    uv run python scripts/run_learned_answerability.py --table-only
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from nlpproj.answerability import ContextSummary, LogisticAnswerability
from nlpproj.baselines import (
    KOREAN_POLAR_ENDINGS,
    KOREAN_WH,
    MajorityClassAnswerability,
    RuleBasedAnswerability,
)
from nlpproj.data import DATASET_ID, LANGS, SPLITS, load_frames, seen_questions
from nlpproj.evaluation import (
    ANSWERABILITY_METRIC_HEADERS,
    ANSWERABILITY_TABLE_METRICS,
    TE_UNSEEN,
    aggregate_reports,
    answerability_report,
    answerability_scores,
    grouped_table_latex,
)
from nlpproj.recurrent import (
    XLMR_EMBEDDING_KEY,
    XLMR_MODEL,
    XLMR_REVISION,
    RecurrentConfig,
    encode,
    load_embeddings,
    load_tokenizer,
    predict_prob,
)
from nlpproj.recurrent import train as train_recurrent
from nlpproj.repro import environment_info, pick_device
from nlpproj.tokenization import PUNCT, token_class, word_tokenize

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "report" / "tables"
RESULTS = ROOT / "results"
RESULTS_JSON = RESULTS / "part5-learned-answerability.json"
ERROR_SAMPLE = RESULTS / "part5-error-sample.csv"
ANNOTATIONS = RESULTS / "part5-error-annotations.csv"

SEEDS = (0, 1, 2)
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
ERRORS_PER_CELL = 5  # sampled per language and error type
ERROR_SAMPLE_SEED = 0
FALSE_ANSWER = "false answer"  # answered an unanswerable question
FALSE_ABSTENTION = "false abstention"  # abstained on an answerable question
ERROR_KINDS = (FALSE_ANSWER, FALSE_ABSTENTION)

# Table 3 leaves out the majority class: its scores follow from the answerable shares
# of Table 1 (precision = share, recall 1, nothing for the unanswerable class), so the
# caption gives its macro-F1 instead. The JSON keeps its full report.
TABLE_NAMES = {
    "rule": "Rule (polar)",
    "logistic": "Logistic regression",
    "recurrent": "BiLSTM (mean of 3 seeds)",
}

# Question words and their English translations, for the check that XLM-R's static
# input embeddings carry some cross-lingual similarity.
EMBEDDING_PROBE = (
    ("ar", "متى", "when"),
    ("ko", "언제", "when"),
    ("te", "ఎప్పుడు", "when"),
    ("ar", "كم", "how many"),
    ("ko", "몇", "how many"),
    ("te", "ఎన్ని", "how many"),
    ("ar", "من", "who"),
    ("ko", "누가", "who"),
    ("te", "ఎవరు", "who"),
    ("ar", "سنة", "year"),
    ("ko", "년", "year"),
    ("te", "సంవత్సరం", "year"),
)


def records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records"))


def rounded(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in values]


# --------------------------------------------------------------------------------------
# Logistic regression
# --------------------------------------------------------------------------------------


def run_logistic(
    use_context: bool, train: pd.DataFrame, validation: pd.DataFrame, ctx: dict, report
) -> tuple[dict[str, object], np.ndarray, LogisticAnswerability]:
    """Select C on validation macro-F1, then describe the selected model."""
    args_train = (train["question"].tolist(), ctx["train"], train["lang"].tolist())
    args_val = (validation["question"].tolist(), ctx["validation"], validation["lang"].tolist())
    y_train = train["answerable"].astype(bool).tolist()
    y_val = validation["answerable"].astype(bool).to_numpy()

    grid = []
    best: tuple[float, float, LogisticAnswerability, np.ndarray] | None = None
    for C in C_GRID:
        model = LogisticAnswerability(use_context=use_context, C=C).fit(*args_train, y_train)
        prob = model.prob_unanswerable(*args_val)
        macro_f1 = answerability_scores(y_val, prob < 0.5)["macro_f1"]
        grid.append({"C": C, "validation_macro_f1": round(macro_f1, 4)})
        print(f"  logistic use_context={use_context} C={C:g}: macro-F1 {macro_f1:.3f}")
        if best is None or macro_f1 > best[0]:  # ties keep the stronger regularisation
            best = (macro_f1, C, model, prob)
    assert best is not None
    _, C, model, prob = best

    train_pred = model.predict(*args_train)
    by_lang: dict[str, list[list]] = {}
    for lang in LANGS:
        mask = (train["lang"] == lang).to_numpy()
        names = set()
        for features in model.featurise(
            train.loc[mask, "question"].tolist(),
            [c for c, m in zip(ctx["train"], mask, strict=True) if m],
            train.loc[mask, "lang"].tolist(),
        ):
            names.update(features)
        weights = model.weights()
        ranked = sorted(names & weights.keys(), key=lambda name: (-weights[name], name))
        by_lang[lang] = [[name, round(weights[name], 3)] for name in ranked[:15]]
    summary = {
        "config": {"use_context": use_context, "C": C, "class_weight": model.class_weight},
        "grid": grid,
        "validation": records(report(y_val, prob < 0.5)),
        "train": records(answerability_report(y_train, train_pred, train["lang"].tolist())),
        "n_features": model.n_features,
        "train_seconds": round(model.train_seconds, 2),
        "top_features": {
            label: [[name, round(w, 3)] for name, w in items]
            for label, items in model.top_features(20).items()
        },
        "top_unanswerable_features_by_language": by_lang,
    }
    return summary, prob, model


# --------------------------------------------------------------------------------------
# Recurrent classifier
# --------------------------------------------------------------------------------------


def run_recurrent(
    config: RecurrentConfig,
    embeddings: torch.Tensor,
    data: dict,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    report,
    *,
    device: str,
    pad_id: int,
    seeds=SEEDS,
) -> tuple[dict[str, object], dict[int, np.ndarray]]:
    y_train = train["answerable"].astype(bool).to_numpy()
    y_val = validation["answerable"].astype(bool).to_numpy()
    reports, per_seed, probs = [], [], {}
    for seed in seeds:
        print(f"  BiLSTM use_context={config.use_context} seed={seed}")
        run = train_recurrent(
            embeddings,
            config,
            data["train"],
            y_train,
            data["validation"],
            y_val,
            seed=seed,
            device=device,
            pad_id=pad_id,
        )
        validation_report = report(y_val, run.validation_prob < 0.5)
        reports.append(validation_report)
        entry = {**run.summary(), "validation": records(validation_report)}
        if seed == seeds[0]:
            train_prob = predict_prob(run.model, data["train"], device)
            entry["train"] = records(
                answerability_report(y_train, train_prob < 0.5, train["lang"].tolist())
            )
        per_seed.append(entry)
        probs[seed] = run.validation_prob
        del run
    mean, sd = aggregate_reports(reports)
    return {
        "config": asdict(config),
        "per_seed": per_seed,
        "validation_mean": records(mean),
        "validation_sd": records(sd),
    }, probs


def embedding_probe(embeddings: torch.Tensor, tokenizer) -> list[dict[str, object]]:
    """Cosine of each question word with its translation, and the translation's rank.

    A word split into several subwords is the mean of their vectors. The rank is the
    translation's position among all 250,002 vocabulary rows by cosine to the question
    word (1 = nearest), and the percentile is that rank over the vocabulary size.
    """
    norms = embeddings.norm(dim=1).clamp_min(1e-12)

    def vector(text: str) -> torch.Tensor:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        v = embeddings[ids].mean(0)
        return v / v.norm()

    out = []
    for lang, word, english in EMBEDDING_PROBE:
        q, e = vector(word), vector(english)
        cosine = float(q @ e)
        sims = (embeddings @ q) / norms
        rank = int((sims > cosine).sum()) + 1
        out.append(
            {
                "lang": lang,
                "word": word,
                "english": english,
                "cosine": round(cosine, 3),
                "rank": rank,
                "percentile": round(100 * rank / embeddings.shape[0], 3),
            }
        )
    return out


def korean_question_forms(train: pd.DataFrame) -> dict[str, int]:
    """Korean training questions by final interrogative ending, interrogative word and label.

    Uses the Part 2 rule's lists (:data:`nlpproj.baselines.KOREAN_POLAR_ENDINGS` and
    :data:`nlpproj.baselines.KOREAN_WH`). Keys read ``<ending|no_ending>_<wh|no_wh>_
    <answerable|unanswerable>``.
    """
    ko = train[train["lang"] == "ko"]
    counts: Counter[str] = Counter()
    for question, answerable in zip(ko["question"], ko["answerable"].astype(bool), strict=True):
        content = [token for token in word_tokenize(question) if token_class(token) != PUNCT]
        ending = bool(content) and content[-1].endswith(KOREAN_POLAR_ENDINGS)
        wh = any(marker in question for marker in KOREAN_WH)
        label = "answerable" if answerable else "unanswerable"
        counts[f"{'ending' if ending else 'no_ending'}_{'wh' if wh else 'no_wh'}_{label}"] += 1
    return {"questions": len(ko), **dict(sorted(counts.items()))}


def unseen_unanswerable(
    validation: pd.DataFrame, mask: np.ndarray, probs: dict[str, np.ndarray]
) -> dict[str, object]:
    """The unanswerable rows of a subset: how many questions they come from, and how many
    of them each model flags."""
    unanswerable = mask & ~validation["answerable"].astype(bool).to_numpy()
    per_question = validation.loc[unanswerable, "question"].value_counts()
    return {
        "rows": int(unanswerable.sum()),
        "distinct_questions": int(len(per_question)),
        "rows_per_question": [int(n) for n in per_question],
        "flagged": {name: int((prob[unanswerable] >= 0.5).sum()) for name, prob in probs.items()},
    }


# --------------------------------------------------------------------------------------
# Error sample
# --------------------------------------------------------------------------------------


def error_sample(
    validation: pd.DataFrame, answerable_pred: np.ndarray, seen: np.ndarray
) -> tuple[list[int], dict[str, dict[str, int]]]:
    """Up to :data:`ERRORS_PER_CELL` errors per language and kind, drawn with a fixed seed."""
    gold = validation["answerable"].astype(bool).to_numpy()
    lang = validation["lang"].to_numpy()
    rng = np.random.default_rng(ERROR_SAMPLE_SEED)
    rows: list[int] = []
    counts: dict[str, dict[str, int]] = {}
    for lg in LANGS:
        counts[lg] = {}
        for kind in ERROR_KINDS:
            wrong = ~gold & answerable_pred if kind == FALSE_ANSWER else gold & ~answerable_pred
            index = np.flatnonzero(wrong & (lang == lg))
            counts[lg][kind] = int(len(index))
            counts[lg][f"{kind} (unseen question)"] = int((~seen[index]).sum())
            take = rng.choice(index, size=min(ERRORS_PER_CELL, len(index)), replace=False)
            rows.extend(sorted(int(k) for k in take))
    return rows, counts


def write_error_sample(
    rows: list[int],
    validation: pd.DataFrame,
    seen: np.ndarray,
    selected: str,
    probs: dict[str, np.ndarray],
    rule_pred: np.ndarray,
) -> None:
    columns = [
        "row", "lang", "error", "seen_in_training", "p_unanswerable", "rule", "logistic",
        "logistic_q_only", "bilstm_seed0", "bilstm_q_only_seed0", "question", "answer", "context",
    ]  # fmt: skip
    gold = validation["answerable"].astype(bool).to_numpy()

    def says(answerable: bool) -> str:
        return "answer" if answerable else "abstain"

    with ERROR_SAMPLE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for k in rows:
            row = validation.iloc[k]
            writer.writerow(
                [
                    k,
                    row["lang"],
                    FALSE_ANSWER if not gold[k] else FALSE_ABSTENTION,
                    int(seen[k]),
                    round(float(probs[selected][k]), 3),
                    says(bool(rule_pred[k])),
                    says(bool(probs["logistic"][k] < 0.5)),
                    says(bool(probs["logistic_question_only"][k] < 0.5)),
                    says(bool(probs["recurrent_seed0"][k] < 0.5)),
                    says(bool(probs["recurrent_question_only_seed0"][k] < 0.5)),
                    row["question"],
                    row["answer"],
                    row["context"],
                ]
            )


def read_annotations(sample_rows: list[int]) -> pd.DataFrame | None:
    """The hand annotations, checked against the sampled rows; ``None`` if not written."""
    if not ANNOTATIONS.exists():
        return None
    notes = pd.read_csv(ANNOTATIONS, dtype={"row": int})
    missing = set(sample_rows) - set(notes["row"])
    extra = set(notes["row"]) - set(sample_rows)
    if missing or extra:
        raise SystemExit(f"annotations do not match the sample: missing {missing}, extra {extra}")
    if notes["category"].isna().any():
        raise SystemExit("every annotated error needs a category")
    return notes


def error_table_latex(sample: pd.DataFrame, notes: pd.DataFrame) -> str:
    """Category counts per language, the error kind in the first column.

    Within a kind, categories are ordered by frequency (ties alphabetically).
    """
    merged = sample[["row", "lang", "error"]].merge(notes[["row", "category"]], on="row")
    langs = list(LANGS)
    lines = [
        "% GENERATED by scripts/run_learned_answerability.py from "
        "results/part5-error-annotations.csv -- edit those, not this file.\n",
        f"\\begin{{tabular}}{{ll{'r' * len(langs)}r}}",
        r"\toprule",
        " & ".join(["", "Category", *(f"\\textsc{{{lang}}}" for lang in langs), "All"]) + r" \\",
    ]
    for kind, label in zip(ERROR_KINDS, ("answered", "abstained"), strict=True):
        block = merged[merged["error"] == kind]
        counts = block["category"].value_counts()
        order = sorted(counts.index, key=lambda category: (-counts[category], category))
        lines.append(r"\midrule")
        for k, category in enumerate(order):
            rows = block[block["category"] == category]
            cells = [str(int((rows["lang"] == lang).sum()) or "--") for lang in langs]
            first = f"\\emph{{{label}}}" if k == 0 else ""
            lines.append(" & ".join([first, category, *cells, str(len(rows))]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def write_tables(summary: dict) -> None:
    TABLES.mkdir(exist_ok=True)
    reports = {
        TABLE_NAMES["rule"]: pd.DataFrame(summary["baselines"]["rule"]["validation"]),
        TABLE_NAMES["logistic"]: pd.DataFrame(summary["logistic"]["full"]["validation"]),
        TABLE_NAMES["recurrent"]: pd.DataFrame(summary["recurrent"]["full"]["validation_mean"]),
    }
    # Full width (table*): a column group per model, so that each language is one row.
    # 23 columns fit the text width only without leading zeros (and with the section's
    # \tabcolsep of 2pt).
    (TABLES / "answerability.tex").write_text(
        grouped_table_latex(
            [(name, report, ANSWERABILITY_TABLE_METRICS) for name, report in reports.items()],
            headers={**ANSWERABILITY_METRIC_HEADERS, "macro_f1": "M-F1"},
            generated_by="scripts/run_learned_answerability.py",
            group_gap="7pt",
            leading_zero=False,
        ),
        encoding="utf-8",
    )
    sample_rows = summary["error_analysis"]["sampled_rows"]
    notes = read_annotations(sample_rows)
    if notes is None:
        print(f"No {ANNOTATIONS.relative_to(ROOT)} yet: error table not written.")
        return
    sample = pd.read_csv(ERROR_SAMPLE, dtype={"row": int})
    (TABLES / "answerability-errors.tex").write_text(
        error_table_latex(sample, notes), encoding="utf-8"
    )


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main(device: str, smoke: bool) -> None:
    started = perf_counter()
    frames = load_frames(SPLITS, LANGS)
    train_frame, validation = frames["train"], frames["validation"]
    if smoke:  # a fixed small sample, to check the pipeline end to end
        train_frame = train_frame.sample(400, random_state=0).reset_index(drop=True)
        validation = validation.sample(200, random_state=0).reset_index(drop=True)
    y_val = validation["answerable"].astype(bool).to_numpy()
    seen = seen_questions(validation["question"].tolist(), train_frame["question"].tolist())
    subsets = {TE_UNSEEN: (validation["lang"] == "te").to_numpy() & ~seen}
    langs_val = validation["lang"].tolist()

    def report(y_true, y_pred):
        return answerability_report(y_true, y_pred, langs_val, subsets=subsets)

    # Part 2 baselines, recomputed so that all of Table 3 comes from one run.
    majority = MajorityClassAnswerability().fit(train_frame["answerable"].astype(bool))
    rule = RuleBasedAnswerability(lexical_cues=False)
    rule_pred = np.asarray(
        rule.predict(validation["question"].tolist(), validation["context"].tolist(), langs_val)
    )
    baselines = {
        "majority": {"validation": records(report(y_val, majority.predict(len(validation))))},
        "rule": {"validation": records(report(y_val, rule_pred))},
    }

    # Logistic regression.
    t0 = perf_counter()
    ctx = {
        "train": [ContextSummary.of(c) for c in train_frame["context"]],
        "validation": [ContextSummary.of(c) for c in validation["context"]],
    }
    print(f"Summarised contexts in {perf_counter() - t0:.0f}s")
    logistic, probs = {}, {}
    for name, use_context in (("full", True), ("question_only", False)):
        logistic[name], prob, _ = run_logistic(use_context, train_frame, validation, ctx, report)
        probs["logistic" if use_context else "logistic_question_only"] = prob

    # Recurrent classifier.
    tokenizer = load_tokenizer()
    t0 = perf_counter()
    embeddings = load_embeddings()
    print(f"Loaded XLM-R embeddings {tuple(embeddings.shape)} in {perf_counter() - t0:.0f}s")
    base = RecurrentConfig(epochs=2) if smoke else RecurrentConfig()
    data = {
        "train": encode(tokenizer, train_frame["question"], train_frame["context"], base),
        "validation": encode(tokenizer, validation["question"], validation["context"], base),
    }
    truncated = {
        split: int(
            sum(
                len(tokenizer(c, add_special_tokens=False)["input_ids"]) > base.max_context
                for c in frame["context"]
            )
        )
        for split, frame in (("train", train_frame), ("validation", validation))
    }
    recurrent = {}
    seeds = SEEDS[:1] if smoke else SEEDS
    for name, use_context in (("full", True), ("question_only", False)):
        config = RecurrentConfig(**{**asdict(base), "use_context": use_context})
        recurrent[name], seed_probs = run_recurrent(
            config,
            embeddings,
            data,
            train_frame,
            validation,
            report,
            device=device,
            pad_id=tokenizer.pad_token_id,
            seeds=seeds,
        )
        prefix = "recurrent" if use_context else "recurrent_question_only"
        for seed, prob in seed_probs.items():
            probs[f"{prefix}_seed{seed}"] = prob
    probe = embedding_probe(embeddings, tokenizer)
    del embeddings

    # The better learned model, by validation macro-F1 over all languages, is the one
    # whose errors are inspected (its seed-0 run for the BiLSTM).
    macro = {
        "logistic": logistic["full"]["validation"][-1]["macro_f1"],
        "recurrent": recurrent["full"]["validation_mean"][-1]["macro_f1"],
    }
    selected = max(macro, key=macro.get)
    selected_prob = probs["logistic" if selected == "logistic" else "recurrent_seed0"]
    sample_rows, error_counts = error_sample(validation, selected_prob < 0.5, seen)

    te_seen = (validation["lang"] == "te").to_numpy() & seen
    diagnostics = {
        "korean_training_question_forms": korean_question_forms(train_frame),
        "te_unseen_unanswerable": unseen_unanswerable(validation, subsets[TE_UNSEEN], probs),
        "te_seen_question_rows": {
            name: answerability_scores(y_val[te_seen], (prob < 0.5)[te_seen])
            for name, prob in probs.items()
        },
        "agreement_with_rule": {
            name: {
                lang: round(
                    float(
                        ((prob < 0.5) == rule_pred)[(validation["lang"] == lang).to_numpy()].mean()
                    ),
                    4,
                )
                for lang in LANGS
            }
            for name, prob in probs.items()
        },
    }

    summary = {
        "dataset": DATASET_ID,
        "languages": list(LANGS),
        "smoke_test": smoke,
        "protocol": {
            "positive_class": "unanswerable",
            "threshold": 0.5,
            "selection": "validation macro-F1 over all languages: C for the logistic "
            "regression; the epoch, per seed, for the BiLSTM",
            "subsets": {
                TE_UNSEEN: {
                    "description": "Telugu validation rows whose question does not occur "
                    "verbatim in the training split",
                    "n": int(subsets[TE_UNSEEN].sum()),
                    "n_unanswerable": int((subsets[TE_UNSEEN] & ~y_val).sum()),
                }
            },
        },
        "baselines": baselines,
        "logistic": logistic,
        "recurrent": {
            "embeddings": {
                "model": XLMR_MODEL,
                "revision": XLMR_REVISION,
                "tensor": XLMR_EMBEDDING_KEY,
                "frozen": True,
            },
            "contexts_truncated": truncated,
            "embedding_probe": probe,
            **recurrent,
        },
        "diagnostics": diagnostics,
        "error_analysis": {
            "model": selected,
            "validation_macro_f1": macro,
            "sample_seed": ERROR_SAMPLE_SEED,
            "per_language_and_kind": ERRORS_PER_CELL,
            "error_counts": error_counts,
            "sampled_rows": sample_rows,
        },
        "validation_probabilities": {
            "row_order": "validation split in dataset order, ar/ko/te only",
            **{name: rounded(prob) for name, prob in probs.items()},
        },
        "training": {
            "n_train_examples": len(train_frame),
            "n_train_unanswerable": int((~train_frame["answerable"].astype(bool)).sum()),
            "n_validation_examples": len(validation),
            "seeds": list(seeds),
            "device": device,
            "torch_threads": torch.get_num_threads(),
            "total_script_seconds": round(perf_counter() - started),
        },
        "environment": environment_info(),
    }

    pd.set_option("display.width", 200)
    for name, recs in (
        ("Majority", baselines["majority"]["validation"]),
        ("Rule (polar)", baselines["rule"]["validation"]),
        ("Logistic regression", logistic["full"]["validation"]),
        ("Logistic regression, question only", logistic["question_only"]["validation"]),
        ("BiLSTM (mean)", recurrent["full"]["validation_mean"]),
        ("BiLSTM, question only (mean)", recurrent["question_only"]["validation_mean"]),
    ):
        print(f"\n== {name}")
        print(pd.DataFrame(recs).round(3).to_string(index=False))
    print(f"\nInspect errors of: {selected}; counts {error_counts}")
    if smoke:
        print("\nSmoke test: nothing written.")
        return

    RESULTS.mkdir(exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_error_sample(sample_rows, validation, seen, selected_key(selected), probs, rule_pred)
    write_tables(summary)
    print(f"\nWrote {TABLES.relative_to(ROOT)}/ and {RESULTS.relative_to(ROOT)}/")


def selected_key(selected: str) -> str:
    return "logistic" if selected == "logistic" else "recurrent_seed0"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="re-render both tables from the results JSON and the annotations",
    )
    parser.add_argument("--smoke", action="store_true", help="small fixed sample, no output")
    parser.add_argument(
        "--device", default=None, help="torch device for the BiLSTM (default: mps, cuda, cpu)"
    )
    args = parser.parse_args()
    if args.table_only:
        write_tables(json.loads(RESULTS_JSON.read_text("utf-8")))
    else:
        main(args.device or pick_device(), args.smoke)
