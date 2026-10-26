#!/usr/bin/env python
"""Part 7: both extensions against the Part 6 model, cross-fitted (docs/part7-predictions.md).

Extension A (kvb125) translates the questions into English (``translate_questions.py``)
and fine-tunes XLM-R on them exactly as in Part 6 (``run_integrated_qa.py train
--questions``, on Colab); its per-seed outputs go to ``results/part7-colab/``.
Extension B (zpn710) keeps the Part 6 model and changes only the no-answer decision
(:mod:`nlpproj.abstention`): one threshold per language, or a gate on the Part 5 BiLSTM's
probability of *unanswerable*. It needs no new model, only the saved Part 6 outputs and
the Part 5 probabilities, and runs in seconds on a CPU.

Every compared number is cross-fitted on the folds of Part 6 (two folds of validation
questions): each fold is decided with thresholds chosen on the other, so methods with
one and with three thresholds are compared fairly. Writes

    results/part7-extensions.json            per seed and mean/s.d.: cross-fitted reports
                                              of the core model, extension A and both
                                              decisions of B; the thresholds of every
                                              fold; differences from the core per seed;
                                              the thresholds frozen for Part 8; the
                                              outcome of each recorded prediction
    report/tables/extensions.tex              Table 8: F1 and macro-F1 of each
    results/part7-translation-sample.csv      validation rows where the translated-
                                              question model and the core model differ
                                              (seed 0), to inspect the translations

    uv run python scripts/run_extensions.py
    uv run python scripts/run_extensions.py --table-only

Until the extension A outputs exist, everything else is computed and Table 8 has no
translation column.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_integrated_qa as core_qa  # noqa: E402
from nlpproj.abstention import (  # noqa: E402
    apply_gate,
    apply_per_language,
    best_gate,
    cross_fit,
    per_language_thresholds,
)
from nlpproj.data import DATASET_ID, LANGS, SPLITS, load_frames, seen_questions  # noqa: E402
from nlpproj.evaluation import (  # noqa: E402
    QA_METRIC_HEADERS,
    TE_UNSEEN,
    aggregate_reports,
    apply_threshold,
    cross_fitted_predictions,
    group_folds,
    grouped_table_latex,
    qa_report,
    squad_example_scores,
)
from nlpproj.repro import environment_info  # noqa: E402

ROOT = core_qa.ROOT
RESULTS = ROOT / "results"
TABLES = ROOT / "report" / "tables"
TRANSLATIONS = RESULTS / "part7-translations.json"
TRANSLATE_RESULTS = RESULTS / "part7-colab"
RESULTS_JSON = RESULTS / "part7-extensions.json"
TRANSLATION_SAMPLE = RESULTS / "part7-translation-sample.csv"
TRANSLATION_ANNOTATIONS = RESULTS / "part7-translation-annotations.csv"
SEEDS = core_qa.SEEDS
FOLDS, FOLD_SEED = core_qa.CROSS_FIT_FOLDS, core_qa.CROSS_FIT_SEED
SAMPLE_PER_CELL = 5  # translation sample: per language, gains and losses each
SAMPLE_SEED = 0

CORE, TRANSLATE, PER_LANGUAGE, GATE = "core", "translate", "per_language", "gate"
# Table 8: method -> column-group name; F1 and macro-F1 for each.
TABLE_GROUPS = {
    CORE: "XLM-R",
    TRANSLATE: "Transl.",
    PER_LANGUAGE: r"Lang.~$\tau$",
    GATE: "+ Gate",
}
TABLE_METRICS = ("f1", "macro_f1")


def records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records"))


def overall(frame: pd.DataFrame, lang: str, metric: str) -> float:
    return float(frame.set_index("lang").loc[lang, metric])


def translate_runs(validation: pd.DataFrame) -> dict[int, dict] | None:
    """Extension A's per-seed outputs, checked against the local translations, or
    ``None`` if they are not all there yet."""
    paths = [core_qa.seed_file(TRANSLATE_RESULTS, s, core_qa.TRANSLATE_PREFIX) for s in SEEDS]
    if not all(p.exists() for p in paths):
        return None
    runs = core_qa.load_runs(validation, TRANSLATE_RESULTS, core_qa.TRANSLATE_PREFIX)
    digest = hashlib.sha256(TRANSLATIONS.read_bytes()).hexdigest()
    for seed, run in runs.items():
        if run["questions"] == "original" or run["questions"]["sha256"] != digest:
            raise SystemExit(f"seed {seed}: not trained on {TRANSLATIONS.name} as it is now")
    return runs


def prediction_outcomes(mean: dict[str, pd.DataFrame]) -> dict[str, dict[str, object]]:
    """Each prediction of docs/part7-predictions.md, checked on the cross-fitted means."""

    def value(method: str, lang: str, metric: str) -> float:
        return overall(mean[method], lang, metric)

    outcomes = {}
    if TRANSLATE in mean:
        gains = {
            lang: value(TRANSLATE, lang, "macro_f1") - value(CORE, lang, "macro_f1")
            for lang in ("ar", "ko")
        }
        outcomes |= {
            "1 translate: F1 above the core": value(TRANSLATE, "all", "f1")
            > value(CORE, "all", "f1"),
            "2 translate: Telugu and unseen-te M-F1 above the core": all(
                value(TRANSLATE, lang, "macro_f1") > value(CORE, lang, "macro_f1")
                for lang in ("te", TE_UNSEEN)
            ),
            "3 translate: ar and ko M-F1 gain at most 0.03": all(g <= 0.03 for g in gains.values()),
        }
    f1_gain = {lang: value(PER_LANGUAGE, lang, "f1") - value(CORE, lang, "f1") for lang in LANGS}
    outcomes |= {
        "4 per-language: F1 above the core, largest gain in te": value(PER_LANGUAGE, "all", "f1")
        > value(CORE, "all", "f1")
        and max(f1_gain, key=f1_gain.get) == "te",
        "5 gate: F1 above per-language, M-F1 at least 0.84": value(GATE, "all", "f1")
        > value(PER_LANGUAGE, "all", "f1")
        and value(GATE, "all", "macro_f1") >= 0.84,
    }
    return {k: {"held": bool(v)} for k, v in outcomes.items()}


def translation_sample(
    validation: pd.DataFrame,
    translations: list[str],
    gold: list[str],
    core: list[str],
    translated: list[str],
    seen: np.ndarray,
) -> list[int]:
    """Up to :data:`SAMPLE_PER_CELL` rows per language where only the translated-question
    model is exact (gain) and where only the core model is (loss), with a fixed seed."""
    core_em, _ = squad_example_scores(gold, core)
    translate_em, _ = squad_example_scores(gold, translated)
    lang = validation["lang"].to_numpy()
    kinds = {
        "gain": (translate_em == 1) & (core_em == 0),
        "loss": (translate_em == 0) & (core_em == 1),
    }
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = []
    with TRANSLATION_SAMPLE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["row", "lang", "outcome", "seen_in_training", "question", "translation", "gold",
             "core_prediction", "translate_prediction", "context"]
        )  # fmt: skip
        for lg in LANGS:
            for kind, mask in kinds.items():
                index = np.flatnonzero(mask & (lang == lg))
                take = rng.choice(index, size=min(SAMPLE_PER_CELL, len(index)), replace=False)
                for k in sorted(int(k) for k in take):
                    row = validation.iloc[k]
                    rows.append(k)
                    writer.writerow(
                        [k, lg, kind, int(seen[k]), row["question"], translations[k], gold[k],
                         core[k], translated[k], row["context"]]
                    )  # fmt: skip
    return rows


def annotation_counts(sample_rows: list[int]) -> dict[str, object] | None:
    """Counts of the hand annotations of the translation sample, checked against the
    sampled rows; ``None`` if they are not written yet."""
    if not TRANSLATION_ANNOTATIONS.exists():
        return None
    notes = pd.read_csv(TRANSLATION_ANNOTATIONS, dtype={"row": int}, keep_default_na=False)
    if sorted(notes["row"]) != sorted(sample_rows):
        raise SystemExit(f"{TRANSLATION_ANNOTATIONS.name} does not match the sampled rows")
    if (notes["category"] == "").any() or (notes["translation"] == "").any():
        raise SystemExit("every annotated row needs a translation judgement and a category")

    def table(column: str) -> dict[str, dict[str, int]]:
        counts = notes.groupby(["outcome", column]).size()
        return {
            outcome: {k: int(v) for k, v in counts[outcome].items()}
            for outcome in counts.index.levels[0]
        }

    return {
        "translation": table("translation"),
        "category": table("category"),
        "checked_by": sorted(set(notes["checked_by"])),
    }


def write_table(summary: dict) -> None:
    groups = [
        (name, pd.DataFrame(summary["methods"][key]["cross_fitted_mean"]), TABLE_METRICS)
        for key, name in TABLE_GROUPS.items()
        if key in summary["methods"]
    ]
    TABLES.mkdir(exist_ok=True)
    (TABLES / "extensions.tex").write_text(
        grouped_table_latex(
            groups,
            headers=QA_METRIC_HEADERS,
            generated_by="scripts/run_extensions.py",
            group_gap="5pt",
            leading_zero=False,
        ),
        encoding="utf-8",
    )


def extension_b(
    d: np.ndarray,
    gate: np.ndarray,
    spans: list[str],
    gold: list[str],
    langs: list[str],
    questions: list[str],
) -> tuple[list[str], list[object], list[str], list[object]]:
    """Cross-fitted predictions and fold thresholds of B1 (per-language) and B2 (gate)."""

    def pick(values: list[str], rows: np.ndarray) -> list[str]:
        return [values[k] for k in rows]

    def choose_languages(rows):
        return per_language_thresholds(
            d[rows], pick(spans, rows), pick(gold, rows), pick(langs, rows)
        )

    def predict_languages(rows, taus):
        return apply_per_language(d[rows], pick(spans, rows), pick(langs, rows), taus)

    def choose_gate(rows):
        return best_gate(d[rows], gate[rows], pick(spans, rows), pick(gold, rows))[:2]

    def predict_gate(rows, thresholds):
        return apply_gate(d[rows], gate[rows], pick(spans, rows), *thresholds)

    language = cross_fit(
        choose_languages, predict_languages, questions, folds=FOLDS, seed=FOLD_SEED
    )
    gated = cross_fit(choose_gate, predict_gate, questions, folds=FOLDS, seed=FOLD_SEED)
    return (*language, *gated)


def evaluate() -> None:
    started = perf_counter()
    frames = load_frames(SPLITS, LANGS)
    train_frame, validation = frames["train"], frames["validation"]
    gold = core_qa.gold_answers(validation)
    contexts = validation["context"].tolist()
    questions = validation["question"].tolist()
    langs = validation["lang"].tolist()
    lang_arr = np.asarray(langs)
    answerable = validation["answerable"].astype(bool).to_numpy()
    seen = seen_questions(questions, train_frame["question"].tolist())
    subsets = {TE_UNSEEN: (lang_arr == "te") & ~seen}

    def report(predictions: list[str]) -> pd.DataFrame:
        return qa_report(gold, predictions, langs, subsets=subsets, answerable=answerable)

    probabilities = json.loads(core_qa.PART5_JSON.read_text("utf-8"))["validation_probabilities"]
    core_runs = core_qa.load_runs(validation)
    translated_runs = translate_runs(validation)

    reports: dict[str, list[pd.DataFrame]] = {CORE: [], PER_LANGUAGE: [], GATE: []}
    if translated_runs is not None:
        reports[TRANSLATE] = []
    per_seed: dict[int, dict] = {}
    cross_predictions: dict[str, dict[int, list[str]]] = {key: {} for key in reports}
    for seed in SEEDS:
        best = core_qa.run_selection(core_runs[seed], gold, contexts)["selected"]
        d, spans = best["d"], best["spans"]
        gate = np.asarray(probabilities[f"recurrent_seed{seed}"], dtype=float)
        if gate.shape != d.shape:
            raise SystemExit("the Part 5 probabilities do not match the validation rows")

        core_pred, core_taus = cross_fitted_predictions(
            d, spans, gold, questions, folds=FOLDS, seed=FOLD_SEED
        )
        language_pred, language_taus, gate_pred, gate_thresholds = extension_b(
            d, gate, spans, gold, langs, questions
        )
        fold_of = group_folds(questions, FOLDS, FOLD_SEED)
        gated = gate > np.array([gate_thresholds[f][1] for f in fold_of])
        methods = {
            CORE: (core_pred, {"fold_taus": core_taus}),
            PER_LANGUAGE: (language_pred, {"fold_taus": language_taus}),
            GATE: (
                gate_pred,
                {
                    "fold_tau_theta": [list(t) for t in gate_thresholds],
                    "gated": {lg: int(gated[lang_arr == lg].sum()) for lg in LANGS}
                    | {"all": int(gated.sum())},
                },
            ),
        }
        if translated_runs is not None:
            translate_best = core_qa.run_selection(translated_runs[seed], gold, contexts)
            t_best = translate_best["selected"]
            t_pred, t_taus = cross_fitted_predictions(
                t_best["d"], t_best["spans"], gold, questions, folds=FOLDS, seed=FOLD_SEED
            )
            at_tau = apply_threshold(t_best["d"], t_best["spans"], t_best["tau"])
            run = translated_runs[seed]
            methods[TRANSLATE] = (
                t_pred,
                {
                    "fold_taus": t_taus,
                    "selected_epoch": t_best["epoch"],
                    "tau": t_best["tau"],
                    "validation_at_tau": records(report(at_tau)),
                    "epochs": [
                        {"epoch": e["epoch"], "tau": e["tau"], "validation_f1": round(e["f1"], 5)}
                        for e in translate_best["epochs"]
                    ],
                    "train_seconds": run["train_seconds"],
                    "total_seconds": run["total_script_seconds"],
                    "peak_gpu_memory_gib": run.get("peak_gpu_memory_gib"),
                    "environment": run["environment"],
                    "windows": run["data"]["windows"],
                    "code": core_qa.code_check(
                        run["code"]["git_commit"], run["environment"]["package_sha256"]
                    ),
                },
            )

        per_seed[seed] = {}
        core_report = report(core_pred)
        for key, (predictions, detail) in methods.items():
            frame = core_report if key == CORE else report(predictions)
            reports[key].append(frame)
            cross_predictions[key][seed] = predictions
            difference = {
                metric: {
                    lang: round(
                        overall(frame, lang, metric) - overall(core_report, lang, metric), 4
                    )
                    for lang in [*LANGS, TE_UNSEEN, "all"]
                }
                for metric in TABLE_METRICS
            }
            per_seed[seed][key] = {
                "cross_fitted": records(frame),
                "difference_from_core": difference,
                "abstentions": int(sum(not p for p in predictions)),
                **detail,
            }

        # Frozen for Part 8: thresholds chosen on the whole validation split.
        taus = per_language_thresholds(d, spans, gold, langs)
        tau, theta, f1 = best_gate(d, gate, spans, gold)
        per_seed[seed]["frozen"] = {
            "core_tau": best["tau"],
            "per_language_taus": taus,
            "gate": {"tau": tau, "theta": theta, "validation_f1_in_sample": round(f1, 5)},
        }
        print(
            f"seed {seed}: F1 core {overall(core_report, 'all', 'f1'):.4f}, "
            + ", ".join(
                f"{key} {overall(reports[key][-1], 'all', 'f1'):.4f}"
                for key in methods
                if key != CORE
            )
        )

    methods_summary, means = {}, {}
    for key, frames_ in reports.items():
        mean, sd = aggregate_reports(frames_)
        means[key] = mean
        methods_summary[key] = {
            "cross_fitted_mean": records(mean),
            "cross_fitted_sd": records(sd),
        }

    outcomes = prediction_outcomes(means)
    sample_rows = None
    if translated_runs is not None:
        translations = json.loads(TRANSLATIONS.read_text("utf-8"))
        from nlpproj.translation import translated_questions

        english = translated_questions(questions, translations["translations"])
        sample_rows = translation_sample(
            validation,
            english,
            gold,
            cross_predictions[CORE][0],
            cross_predictions[TRANSLATE][0],
            seen,
        )

    summary = {
        "dataset": DATASET_ID,
        "languages": list(LANGS),
        "predictions": "docs/part7-predictions.md",
        "protocol": {
            "cross_fitted": f"{FOLDS} folds of validation questions (seed {FOLD_SEED}), the "
            "folds of Part 6; each fold is decided with thresholds chosen on the other",
            "objective": "every threshold maximises validation SQuAD-v2 F1",
            "core": "Part 6 XLM-R at its selected epoch; abstain when d > tau",
            "translate": "XLM-R fine-tuned as in Part 6 on NLLB translations of the questions",
            "per_language": "Part 6 XLM-R; abstain when d > tau of the question's language",
            "gate": "Part 6 XLM-R; abstain when d > tau or the Part 5 BiLSTM (same seed) gives "
            "P(unanswerable) > theta; (tau, theta) chosen jointly",
            "subsets": {TE_UNSEEN: int(subsets[TE_UNSEEN].sum())},
        },
        "methods": methods_summary,
        "per_seed": per_seed,
        "prediction_outcomes": outcomes,
        "translation_sample": {
            "seed": 0,
            "sample_seed": SAMPLE_SEED,
            "per_language_and_outcome": SAMPLE_PER_CELL,
            "rows": sample_rows,
            "annotations": annotation_counts(sample_rows) if sample_rows else None,
        },
        "evaluate_seconds": round(perf_counter() - started),
        "environment": environment_info(),
    }
    pd.set_option("display.width", 200)
    show = ["lang", "n", "em", "f1", "f1_ans", "em_unans", "macro_f1"]
    for key, mean in means.items():
        print(f"\n== {key} (cross-fitted, mean of {len(SEEDS)} seeds)")
        print(mean[show].round(3).to_string(index=False))
    print("\n== Predictions")
    for name, outcome in outcomes.items():
        print(f"  {'held' if outcome['held'] else 'REFUTED'}: {name}")
    RESULTS_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_table(summary)
    print(f"\nWrote {RESULTS_JSON.relative_to(ROOT)} and report/tables/extensions.tex")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--table-only", action="store_true", help="re-render Table 8 from the results JSON"
    )
    args = parser.parse_args(argv)
    if args.table_only:
        write_table(json.loads(RESULTS_JSON.read_text("utf-8")))
    else:
        evaluate()


if __name__ == "__main__":
    main(sys.argv[1:])
