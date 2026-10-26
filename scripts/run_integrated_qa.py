#!/usr/bin/env python
"""Part 6: integrated multilingual QA with a fine-tuned XLM-R (:mod:`nlpproj.integrated_qa`).

Two steps, so that the GPU is needed only for the first.

``train`` fine-tunes one seed and records, after every epoch, each validation example's
null score and best spans. It runs on a Colab GPU, from the package installed as a wheel
(the repository is never cloned there; see ``notebooks/part6_colab.ipynb``):

    python run_integrated_qa.py train --seed 0 --out /content/drive/MyDrive/part6 \\
        --code-commit <commit the wheel was built from>

It writes ``<out>/part6-seed<S>.json`` (rewritten after every epoch) and the selected
epoch's model to ``<out>/checkpoint-seed<S>/``. The epoch is selected by validation
SQuAD-v2 F1 at that epoch's best no-answer threshold.

``evaluate`` runs locally, without a GPU, from the per-seed files copied to
``results/part6-colab/``. It chooses each seed's threshold and epoch on validation,
scores everything under the shared protocol, and writes

    report/tables/integrated-qa.tex          Table 7: the Rule + labeller pipeline and
                                              XLM-R (means of 3 seeds), per language,
                                              Telugu rows with an unseen question, all
    report/tables/integrated-qa-errors.tex   categories of the inspected errors, from
                                              the hand annotations
    results/part6-integrated-qa.json          per-seed thresholds, epochs and reports;
                                              threshold 0 and cross-fitted thresholds;
                                              the pipeline and empty baselines; forced
                                              spans under the Part 3 code and SQuAD-v2
                                              EM; agreement and McNemar tests against the
                                              Part 5 classifiers, also with every
                                              threshold tuned for macro-F1 (cross-
                                              fitted); error counts; timings,
                                              hardware and the code check
    results/part6-error-sample.csv            the sampled validation errors to inspect

The pipeline baseline needs no new model: the Part 2 polar rule decides abstention, and
otherwise the answer is the Part 3 labeller's best non-empty span (retrained here with
its recorded settings, seeds 0-2; about 3 minutes on a laptop CPU).

    uv run python scripts/run_integrated_qa.py evaluate
    uv run python scripts/run_integrated_qa.py evaluate --table-only

A check of the whole training step on a small fixed sample (on MPS here), which writes
nothing unless ``--out`` is given:

    uv run python scripts/run_integrated_qa.py train --seed 0 --smoke

Part 7 (extension A) reuses ``train`` unchanged except for the question text:
``--questions results/part7-translations.json`` replaces every question by its English
translation (``scripts/translate_questions.py``) and names the outputs
``part7-translate-seed<S>.json``. The row digests stay those of the original questions,
so the runs line up with Part 6's. ``scripts/run_extensions.py`` evaluates them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from nlpproj.data import DATASET_ID, LANGS, SPLITS, load_frames, seen_questions
from nlpproj.evaluation import (
    QA_METRIC_HEADERS,
    TE_UNSEEN,
    aggregate_reports,
    answerability_report,
    apply_threshold,
    best_threshold,
    cross_fitted_abstentions,
    cross_fitted_predictions,
    grouped_table_latex,
    qa_report,
    qa_scores,
    span_report,
    squad_example_scores,
    squad_gold,
)
from nlpproj.integrated_qa import (
    QAConfig,
    build_windows,
    check_pair_layout,
    decode,
    example_digest,
    load_model,
    load_tokenizer,
    outputs_from_json,
    outputs_to_json,
    predict_logits,
    tokenize,
    train_epochs,
    updates_per_epoch,
    window_statistics,
)
from nlpproj.repro import environment_info, pick_device, source_digest

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "report" / "tables"
RESULTS = ROOT / "results"
COLAB_RESULTS = RESULTS / "part6-colab"
RESULTS_JSON = RESULTS / "part6-integrated-qa.json"
ERROR_SAMPLE = RESULTS / "part6-error-sample.csv"
ANNOTATIONS = RESULTS / "part6-error-annotations.csv"
PART3_JSON = RESULTS / "part3-span-labelling.json"
PART5_JSON = RESULTS / "part5-learned-answerability.json"

SEEDS = (0, 1, 2)
SMOKE_TRAIN, SMOKE_VALIDATION = 96, 48  # fixed samples (random_state=0) for --smoke
CROSS_FIT_FOLDS = 2
CROSS_FIT_SEED = 0
ERRORS_PER_CELL = 3  # sampled per language and error kind
ERROR_SAMPLE_SEED = 0
FALSE_ANSWER = "false answer"  # answered an unanswerable question
FALSE_ABSTENTION = "false abstention"  # abstained on an answerable question
WRONG_SPAN = "wrong span"  # answered an answerable question, not exactly
ERROR_KINDS = (FALSE_ANSWER, FALSE_ABSTENTION, WRONG_SPAN)

# Table 7: model name -> metric columns. The empty output (always abstain) is in the
# caption: its EM and F1 equal the unanswerable share of Table 1.
TABLE_GROUPS = {
    "pipeline": ("Pipeline", ("em", "f1")),
    "xlmr": ("XLM-R", ("em", "f1", "f1_ans", "em_unans", "macro_f1")),
}


PART6_PREFIX = "part6"
TRANSLATE_PREFIX = "part7-translate"  # Part 7, extension A: translated questions


def seed_file(out: Path, seed: int, prefix: str = PART6_PREFIX) -> Path:
    return out / f"{prefix}-seed{seed}.json"


def gold_answers(frame: pd.DataFrame) -> list[str]:
    return squad_gold(frame["answerable"].astype(bool).tolist(), frame["answer"].tolist())


# --------------------------------------------------------------------------------------
# train (Colab)
# --------------------------------------------------------------------------------------


def make_deterministic(device: str) -> None:
    """Ask PyTorch for deterministic kernels, warning (not failing) where it has none."""
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def train(
    seed: int,
    out: Path | None,
    device: str,
    smoke: bool,
    code_commit: str | None,
    save: bool,
    questions: Path | None = None,
) -> None:
    started = perf_counter()
    make_deterministic(device)
    config = QAConfig(epochs=1) if smoke else QAConfig()
    frames = load_frames(SPLITS, LANGS)
    train_frame, validation = frames["train"], frames["validation"]
    if smoke:
        train_frame = train_frame.sample(SMOKE_TRAIN, random_state=0).reset_index(drop=True)
        validation = validation.sample(SMOKE_VALIDATION, random_state=0).reset_index(drop=True)
    prefix, translation = PART6_PREFIX, None
    for frame in (train_frame, validation):
        frame["model_question"] = frame["question"]
    if questions is not None:
        from nlpproj.translation import translated_questions

        loaded = json.loads(questions.read_text("utf-8"))
        for frame in (train_frame, validation):
            frame["model_question"] = translated_questions(
                frame["question"].tolist(), loaded["translations"]
            )
        prefix = TRANSLATE_PREFIX
        translation = {
            "file": questions.name,
            "sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
            "config": loaded["config"],
        }
        print(f"Questions: translations from {questions.name} ({loaded['config']['model']})")

    tokenizer = load_tokenizer(config)
    check_pair_layout(tokenizer)
    cls_id, sep_id, pad_id = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
    data, windows, stats = {}, {}, {}
    for split, frame in (("train", train_frame), ("validation", validation)):
        labels = {
            "answerable": frame["answerable"].astype(bool).tolist(),
            "answer_starts": frame["answer_start"].astype(int).tolist(),
            "answers": frame["answer"].tolist(),
        }
        data[split] = tokenize(
            tokenizer, frame["model_question"], frame["context"], config.max_question
        )
        windows[split] = build_windows(data[split], config, cls_id, sep_id, **labels)
        stats[split] = window_statistics(windows[split], data[split], *labels.values())
        print(f"{split}: {stats[split]}")

    model = load_model(config, seed)
    gold = gold_answers(validation)
    contexts = validation["context"].tolist()
    record = {
        "part": 6 if translation is None else 7,
        "dataset": DATASET_ID,
        "languages": list(LANGS),
        "smoke_test": smoke,
        "seed": seed,
        "config": asdict(config),
        "code": {"git_commit": code_commit, "script": Path(__file__).name},
        "questions": translation or "original",
        "data": {
            "n_train_examples": len(train_frame),
            "n_validation_examples": len(validation),
            "windows": stats,
            "updates_per_epoch": updates_per_epoch(len(windows["train"]), config),
            "validation_row_order": "validation split in dataset order, ar/ko/te only",
            "validation_digests": [
                example_digest(q, c)
                for q, c in zip(validation["question"], validation["context"], strict=True)
            ],
        },
        "no_answer_score": "d = null - best; the empty answer when d > tau",
        "epochs": [],
        "environment": environment_info(),
    }
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best: tuple[float, int, dict[str, torch.Tensor] | None] = (-1.0, 0, None)
    for epoch in train_epochs(
        model, windows["train"], config, seed=seed, device=device, pad_id=pad_id
    ):
        t0 = perf_counter()
        start, end = predict_logits(
            model, windows["validation"], config, device=device, pad_id=pad_id
        )
        outputs = decode(windows["validation"], data["validation"], start, end, config)
        d = [o.no_answer_score for o in outputs]
        spans = [o.best_text(c) for o, c in zip(outputs, contexts, strict=True)]
        tau, f1 = best_threshold(d, spans, gold)
        at_zero = qa_scores(gold, apply_threshold(d, spans, 0.0))
        seconds = perf_counter() - t0
        print(
            f"  seed {seed} epoch {epoch.epoch}: loss {epoch.train_loss:.4f}, "
            f"validation F1 {f1:.4f} at tau {tau:.3f} (F1 {at_zero['f1']:.4f} at 0); "
            f"train {epoch.seconds:.0f}s, validation {seconds:.0f}s"
        )
        record["epochs"].append(
            {
                "epoch": epoch.epoch,
                "train_loss": round(epoch.train_loss, 5),
                "updates": epoch.updates,
                "train_seconds": round(epoch.seconds, 1),
                "validation_seconds": round(seconds, 1),
                "best_tau": tau,
                "validation_f1_at_best_tau": round(f1, 5),
                "validation": outputs_to_json(outputs),
            }
        )
        if f1 > best[0]:  # ties keep the earlier epoch
            state = None
            if save and out is not None:
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = (f1, epoch.epoch, state)
        record["selected_epoch"] = best[1]
        record["train_seconds"] = round(sum(e["train_seconds"] for e in record["epochs"]), 1)
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            seed_file(out, seed, prefix).write_text(json.dumps(record) + "\n", encoding="utf-8")

    if device == "cuda":
        record["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if save and out is not None and best[2] is not None:
        selected = record["epochs"][best[1] - 1]
        model.load_state_dict(best[2])
        name = (
            f"checkpoint-seed{seed}" if translation is None else f"checkpoint-{prefix}-seed{seed}"
        )
        checkpoint = out / name
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        frozen = {
            "seed": seed,
            "epoch": best[1],
            "tau": selected["best_tau"],
            "config": asdict(config),
            "questions": translation or "original",
        }
        (checkpoint / "part6-frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
        record["checkpoint"] = checkpoint.name
    record["total_script_seconds"] = round(perf_counter() - started)
    seconds = record["total_script_seconds"]
    print(f"Selected epoch {best[1]} (validation F1 {best[0]:.4f}); {seconds}s")
    if out is None:
        print("Smoke test: nothing written." if smoke else "No --out: nothing written.")
        return
    seed_file(out, seed, prefix).write_text(json.dumps(record) + "\n", encoding="utf-8")
    print(f"Wrote {seed_file(out, seed, prefix)}")


# --------------------------------------------------------------------------------------
# evaluate (local)
# --------------------------------------------------------------------------------------


def records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records"))


def code_check(commit: str | None, digest: str) -> dict[str, object]:
    """Whether the package digest a run recorded matches the sources of its commit."""
    if not commit:
        return {"commit": None, "package_sha256": digest, "matches_commit": None}
    try:
        names = subprocess.run(
            ["git", "ls-tree", "--name-only", commit, "src/nlpproj/"],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout.split()
        files = {
            Path(name).name: subprocess.run(
                ["git", "show", f"{commit}:{name}"], capture_output=True, check=True, cwd=ROOT
            ).stdout
            for name in names
            if name.endswith(".py")
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": commit, "package_sha256": digest, "matches_commit": None}
    return {
        "commit": commit,
        "package_sha256": digest,
        "matches_commit": source_digest(files) == digest,
    }


def load_runs(
    validation: pd.DataFrame, directory: Path = COLAB_RESULTS, prefix: str = PART6_PREFIX
) -> dict[int, dict]:
    """The per-seed Colab files, checked against the local validation split."""
    digests = [
        example_digest(q, c)
        for q, c in zip(validation["question"], validation["context"], strict=True)
    ]
    runs = {}
    for seed in SEEDS:
        path = seed_file(directory, seed, prefix)
        if not path.exists():
            raise SystemExit(f"missing {path.relative_to(ROOT)}: run the Colab notebook first")
        run = json.loads(path.read_text("utf-8"))
        if run["smoke_test"] or run["seed"] != seed:
            raise SystemExit(f"{path.name}: a smoke test or the wrong seed")
        if run["data"]["validation_digests"] != digests:
            raise SystemExit(f"{path.name}: validation rows differ from the local split")
        if len(run["epochs"]) != run["config"]["epochs"]:
            raise SystemExit(
                f"{path.name}: {len(run['epochs'])} of {run['config']['epochs']} epochs"
            )
        runs[seed] = run
    return runs


def run_selection(run: dict, gold: list[str], contexts: list[str]) -> dict[str, object]:
    """Each epoch's best threshold and F1; the epoch with the highest F1 (ties: earlier)."""
    epochs = []
    for record in run["epochs"]:
        outputs = outputs_from_json(record["validation"])
        d = np.array([o.no_answer_score for o in outputs])
        spans = [o.best_text(c) for o, c in zip(outputs, contexts, strict=True)]
        tau, f1 = best_threshold(d, spans, gold)
        epochs.append(
            {
                "epoch": record["epoch"],
                "tau": tau,
                "f1": f1,
                "d": d,
                "spans": spans,
                "outputs": outputs,
            }
        )
    best = max(epochs, key=lambda e: (e["f1"], -e["epoch"]))
    if best["epoch"] != run["selected_epoch"]:
        raise SystemExit(
            f"seed {run['seed']}: selected epoch {best['epoch']}, but Colab saved "
            f"{run['selected_epoch']}"
        )
    return {"epochs": epochs, "selected": best}


def word_span(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int] | None:
    """The Part 3 word tokens overlapping a character span, as a half-open token span."""
    covered = [k for k, (s, e) in enumerate(offsets) if s < end and e > start]
    return (covered[0], covered[-1] + 1) if covered else None


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, object]:
    """Exact (binomial) McNemar test on paired correct/incorrect decisions."""
    from scipy.stats import binomtest

    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    n = only_a + only_b
    p = binomtest(min(only_a, only_b), n, 0.5).pvalue if n else 1.0
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": float(p)}


def pipeline_spans(train_frame: pd.DataFrame, validation: pd.DataFrame) -> dict[str, object]:
    """The Part 3 labeller, retrained with its recorded settings: each seed's best
    non-empty validation span (word tokens) and its exact match, to check the rerun."""
    from nlpproj.bio import to_bio
    from nlpproj.span_labeller import QuestionConditionedLabeller

    part3 = json.loads(PART3_JSON.read_text("utf-8"))
    examples = {
        name: [
            to_bio(r.context, bool(r.answerable), int(r.answer_start), r.answer)
            for r in frame.itertuples()
        ]
        for name, frame in (("train", train_frame), ("validation", validation))
    }
    probe = QuestionConditionedLabeller.from_results(part3, "question_conditioned", seed=0)
    t0 = perf_counter()
    train_features = probe.featurise(
        train_frame["question"].tolist(),
        train_frame["lang"].tolist(),
        [e.tokens for e in examples["train"]],
    )
    validation_features = probe.featurise(
        validation["question"].tolist(),
        validation["lang"].tolist(),
        [e.tokens for e in examples["validation"]],
    )
    print(f"Featurised the labeller's inputs in {perf_counter() - t0:.0f}s")
    labels = np.concatenate([np.asarray(e.labels, dtype=np.int8) for e in examples["train"]])
    gold = [e.span for e in examples["validation"]]
    langs = validation["lang"].tolist()
    forced, reproduced = {}, {}
    from nlpproj.bio import decode_single_span

    for seed in SEEDS:
        labeller = QuestionConditionedLabeller.from_results(
            part3, "question_conditioned", seed=seed
        )
        labeller.fit_features(train_features[0], labels)
        decisions = [
            decode_single_span(lp) for lp in labeller.log_probs_from_features(*validation_features)
        ]
        forced[seed] = [d.best_span for d in decisions]
        em = span_report(gold, [d.span for d in decisions], langs).iloc[-1]["em"]
        recorded = part3["models"]["question_conditioned"]["per_seed"][str(seed)]["validation"]
        reproduced[seed] = {"em": float(em), "recorded_em": recorded[-1]["em"]}
        print(f"  labeller seed {seed}: EM {em:.4f} (recorded {recorded[-1]['em']:.4f})")
        if not np.isclose(em, recorded[-1]["em"]):
            raise SystemExit("the retrained labeller does not reproduce Part 3")
    return {"forced": forced, "examples": examples["validation"], "reproduced": reproduced}


def error_sample(
    validation: pd.DataFrame, predictions: list[str], gold: list[str], answerable: np.ndarray
) -> tuple[list[int], dict[str, dict[str, int]], dict[int, str]]:
    """Up to :data:`ERRORS_PER_CELL` errors per language and kind, drawn with a fixed seed."""
    em, _ = squad_example_scores(gold, predictions)
    has_gold = np.asarray(answerable, dtype=bool)
    answered = np.array([bool(p) for p in predictions])
    kinds = {
        FALSE_ANSWER: ~has_gold & answered,
        FALSE_ABSTENTION: has_gold & ~answered,
        WRONG_SPAN: has_gold & answered & (em == 0),
    }
    lang = validation["lang"].to_numpy()
    rng = np.random.default_rng(ERROR_SAMPLE_SEED)
    rows, counts, kind_of = [], {}, {}
    for lg in LANGS:
        counts[lg] = {}
        for kind in ERROR_KINDS:
            index = np.flatnonzero(kinds[kind] & (lang == lg))
            counts[lg][kind] = int(len(index))
            take = rng.choice(index, size=min(ERRORS_PER_CELL, len(index)), replace=False)
            for k in sorted(int(k) for k in take):
                rows.append(k)
                kind_of[k] = kind
    return rows, counts, kind_of


def write_error_sample(rows, kind_of, validation, seen, selected, gold, columns) -> None:
    header = [
        "row", "lang", "error", "seen_in_training", "no_answer_score", "tau", "prediction",
        "gold", "f1", "second_span", "rule", "bilstm_seed0", "labeller_span_seed0", "question",
        "context",
    ]  # fmt: skip
    _, f1 = squad_example_scores(gold, selected["predictions"])
    with ERROR_SAMPLE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for k in rows:
            row = validation.iloc[k]
            spans = selected["outputs"][k].spans
            second = row["context"][spans[1][0] : spans[1][1]] if len(spans) > 1 else ""
            writer.writerow(
                [
                    k, row["lang"], kind_of[k], int(seen[k]), round(float(selected["d"][k]), 3),
                    round(selected["tau"], 3), selected["predictions"][k], gold[k],
                    round(float(f1[k]), 3), second, columns["rule"][k], columns["bilstm"][k],
                    columns["labeller"][k], row["question"], row["context"],
                ]
            )  # fmt: skip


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
    """Category counts per language, the error kind in the first column; within a kind,
    categories by frequency (ties alphabetically)."""
    merged = sample[["row", "lang", "error"]].merge(notes[["row", "category"]], on="row")
    langs = list(LANGS)
    lines = [
        "% GENERATED by scripts/run_integrated_qa.py from "
        "results/part6-error-annotations.csv -- edit those, not this file.\n",
        f"\\begin{{tabular}}{{ll{'r' * len(langs)}r}}",
        r"\toprule",
        " & ".join(["", "Category", *(f"\\textsc{{{lang}}}" for lang in langs), "All"]) + r" \\",
    ]
    labels = {FALSE_ANSWER: "answered", FALSE_ABSTENTION: "abstained", WRONG_SPAN: "wrong span"}
    for kind in ERROR_KINDS:
        block = merged[merged["error"] == kind]
        counts = block["category"].value_counts()
        order = sorted(counts.index, key=lambda category: (-counts[category], category))
        lines.append(r"\midrule")
        for k, category in enumerate(order):
            rows = block[block["category"] == category]
            cells = [str(int((rows["lang"] == lang).sum()) or "--") for lang in langs]
            first = f"\\emph{{{labels[kind]}}}" if k == 0 else ""
            lines.append(" & ".join([first, category, *cells, str(len(rows))]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_tables(summary: dict) -> None:
    TABLES.mkdir(exist_ok=True)
    reports = {
        "pipeline": pd.DataFrame(summary["pipeline"]["validation_mean"]),
        "xlmr": pd.DataFrame(summary["xlmr"]["validation_mean"]),
    }
    (TABLES / "integrated-qa.tex").write_text(
        grouped_table_latex(
            [(name, reports[key], metrics) for key, (name, metrics) in TABLE_GROUPS.items()],
            headers=QA_METRIC_HEADERS,
            generated_by="scripts/run_integrated_qa.py",
            group_gap="5pt",
        ),
        encoding="utf-8",
    )
    notes = read_annotations(summary["error_analysis"]["sampled_rows"])
    if notes is None:
        print(f"No {ANNOTATIONS.name} yet: error table not written.")
        return
    sample = pd.read_csv(ERROR_SAMPLE, dtype={"row": int})
    (TABLES / "integrated-qa-errors.tex").write_text(
        error_table_latex(sample, notes), encoding="utf-8"
    )


def evaluate() -> None:
    started = perf_counter()
    frames = load_frames(SPLITS, LANGS)
    train_frame, validation = frames["train"], frames["validation"]
    gold = gold_answers(validation)
    contexts = validation["context"].tolist()
    questions = validation["question"].tolist()
    langs = validation["lang"].tolist()
    gold_answerable = validation["answerable"].astype(bool).to_numpy()
    lang_arr = np.asarray(langs)
    seen = seen_questions(questions, train_frame["question"].tolist())
    subsets = {TE_UNSEEN: (validation["lang"] == "te").to_numpy() & ~seen}

    def report(predictions):
        return qa_report(gold, predictions, langs, subsets=subsets, answerable=gold_answerable)

    runs = load_runs(validation)
    per_seed, selected = {}, {}
    reports = {"validation": [], "tau_zero": [], "cross_fitted": [], "forced_span": []}
    labeller = pipeline_spans(train_frame, validation)
    gold_spans = [e.span for e in labeller["examples"]]
    word_offsets = [list(e.offsets) for e in labeller["examples"]]
    for seed, run in runs.items():
        choice = run_selection(run, gold, contexts)
        best = choice["selected"]
        best["predictions"] = apply_threshold(best["d"], best["spans"], best["tau"])
        selected[seed] = best
        at_tau = report(best["predictions"])
        at_zero = report(apply_threshold(best["d"], best["spans"], 0.0))
        crossed, fold_taus = cross_fitted_predictions(
            best["d"], best["spans"], gold, questions, folds=CROSS_FIT_FOLDS, seed=CROSS_FIT_SEED
        )
        crossed_report = report(crossed)
        forced = [
            word_span(word_offsets[k], *o.spans[0][:2]) if o.spans else None
            for k, o in enumerate(best["outputs"])
        ]
        forced_report = span_report(gold_spans, forced, langs)
        # The same forced spans under SQuAD-v2 EM (normalised strings, Table 7's scoring)
        # rather than the Part 3 code's exact word span.
        forced_em, _ = squad_example_scores(gold, best["spans"])
        forced_squad_em_ans = {
            lang: round(float(forced_em[gold_answerable & (lang_arr == lang)].mean()), 4)
            for lang in LANGS
        } | {"all": round(float(forced_em[gold_answerable].mean()), 4)}
        for key, value in zip(
            reports, (at_tau, at_zero, crossed_report, forced_report), strict=True
        ):
            reports[key].append(value)
        per_seed[seed] = {
            "selected_epoch": best["epoch"],
            "tau": best["tau"],
            "epochs": [
                {
                    "epoch": e["epoch"],
                    "tau": e["tau"],
                    "validation_f1": round(e["f1"], 5),
                    "train_loss": r["train_loss"],
                    "train_seconds": r["train_seconds"],
                }
                for e, r in zip(choice["epochs"], run["epochs"], strict=True)
            ],
            "validation": records(at_tau),
            "tau_zero": records(at_zero),
            "cross_fitted": {"fold_taus": fold_taus, "validation": records(crossed_report)},
            "forced_span": records(forced_report),
            "forced_span_squad_em_ans": forced_squad_em_ans,
            "abstentions": int(sum(not p for p in best["predictions"])),
            "train_seconds": run["train_seconds"],
            "total_seconds": run["total_script_seconds"],
            "peak_gpu_memory_gib": run.get("peak_gpu_memory_gib"),
            "environment": run["environment"],
            "code": code_check(run["code"]["git_commit"], run["environment"]["package_sha256"]),
        }
        overall = at_tau.iloc[-1]
        print(
            f"seed {seed}: epoch {best['epoch']}, tau {best['tau']:.3f}, "
            f"F1 {overall['f1']:.4f}, EM {overall['em']:.4f}"
        )

    def mean_sd(key: str) -> dict[str, list]:
        mean, sd = aggregate_reports(reports[key])
        return {f"{key}_mean": records(mean), f"{key}_sd": records(sd)}

    # Pipeline baseline: the polar rule abstains, otherwise the labeller's forced span.
    from nlpproj.baselines import RuleBasedAnswerability
    from nlpproj.bio import span_to_char

    rule = np.asarray(
        RuleBasedAnswerability(lexical_cues=False).predict(questions, contexts, langs)
    )
    pipeline_reports, labeller_forced_reports, pipeline_predictions = [], [], {}
    for seed, spans in labeller["forced"].items():
        texts = [
            span_to_char(contexts[k], word_offsets[k], span)[1] if span is not None else ""
            for k, span in enumerate(spans)
        ]
        predictions = [t if ok else "" for t, ok in zip(texts, rule, strict=True)]
        pipeline_predictions[seed] = predictions
        pipeline_reports.append(report(predictions))
        labeller_forced_reports.append(span_report(gold_spans, spans, langs))
    pipeline_mean, pipeline_sd = aggregate_reports(pipeline_reports)
    forced_mean, forced_sd = aggregate_reports(labeller_forced_reports)

    # Abstention against the Part 5 classifiers, per example (positive: unanswerable).
    part5 = json.loads(PART5_JSON.read_text("utf-8"))["validation_probabilities"]
    classifiers = {
        "rule": rule,
        "logistic": np.asarray(part5["logistic"]) < 0.5,
        **{f"bilstm_seed{s}": np.asarray(part5[f"recurrent_seed{s}"]) < 0.5 for s in SEEDS},
    }
    comparison = {}
    for seed in SEEDS:
        answered = np.array([bool(p) for p in selected[seed]["predictions"]])
        correct = answered == gold_answerable
        comparison[seed] = {}
        for name, says_answerable in classifiers.items():
            if name.startswith("bilstm") and name != f"bilstm_seed{seed}":
                continue
            agree = answered == says_answerable
            comparison[seed][name] = {
                "agreement": {
                    lang: round(float(agree[lang_arr == lang].mean()), 4) for lang in LANGS
                }
                | {"all": round(float(agree.mean()), 4)},
                "mcnemar": mcnemar(correct, says_answerable == gold_answerable),
            }

    # The same comparison with every threshold tuned for validation macro-F1, cross-fitted
    # as above: XLM-R's tau serves SQuAD-v2 F1 and the Part 5 classifiers use a fixed 0.5,
    # so the comparison above mixes abstention with how each threshold was chosen.
    def macro_tuned(score: np.ndarray) -> tuple[np.ndarray, list[float]]:
        return cross_fitted_abstentions(
            score, gold_answerable, questions, folds=CROSS_FIT_FOLDS, seed=CROSS_FIT_SEED
        )

    def answerability(abstain: np.ndarray) -> pd.DataFrame:
        return answerability_report(gold_answerable, ~abstain, langs, subsets=subsets)

    logistic_abstain, logistic_thresholds = macro_tuned(np.asarray(part5["logistic"]))
    macro_comparison, macro_reports = {}, {"xlmr": [], "bilstm": []}
    for seed in SEEDS:
        xlmr_abstain, xlmr_thresholds = macro_tuned(selected[seed]["d"])
        bilstm_abstain, bilstm_thresholds = macro_tuned(np.asarray(part5[f"recurrent_seed{seed}"]))
        macro_reports["xlmr"].append(answerability(xlmr_abstain))
        macro_reports["bilstm"].append(answerability(bilstm_abstain))
        xlmr_correct = xlmr_abstain != gold_answerable
        macro_comparison[seed] = {
            "fold_thresholds": {
                "xlmr": xlmr_thresholds,
                "logistic": logistic_thresholds,
                f"bilstm_seed{seed}": bilstm_thresholds,
            },
            "mcnemar": {
                "logistic": mcnemar(xlmr_correct, logistic_abstain != gold_answerable),
                f"bilstm_seed{seed}": mcnemar(xlmr_correct, bilstm_abstain != gold_answerable),
            },
        }
    macro_tuned_summary = {
        "description": "abstention with each model's threshold tuned for validation "
        f"macro-F1 over all languages, cross-fitted ({CROSS_FIT_FOLDS} folds of questions, "
        f"seed {CROSS_FIT_SEED}, the folds of cross_fitted); McNemar tests per seed",
        "per_seed": macro_comparison,
        "logistic": records(answerability(logistic_abstain)),
        **{f"{name}_mean": records(aggregate_reports(r)[0]) for name, r in macro_reports.items()},
        **{f"{name}_sd": records(aggregate_reports(r)[1]) for name, r in macro_reports.items()},
    }

    # Errors of seed 0 at its own threshold.
    rows, error_counts, kind_of = error_sample(
        validation, selected[0]["predictions"], gold, gold_answerable
    )
    says = {True: "answer", False: "abstain"}
    columns = {
        "rule": [says[bool(v)] for v in rule],
        "bilstm": [says[bool(v)] for v in classifiers["bilstm_seed0"]],
        "labeller": [
            span_to_char(contexts[k], word_offsets[k], s)[1] if s is not None else ""
            for k, s in enumerate(labeller["forced"][0])
        ],
    }

    first = runs[SEEDS[0]]
    summary = {
        "dataset": DATASET_ID,
        "languages": list(LANGS),
        "protocol": {
            "no_answer_score": "d = null score (start+end logit of <s>, minimum over windows) "
            "minus the best span score (start+end logit, passage subwords, start <= end, at "
            "most 64 subwords, top 20 x 20 per window)",
            "decision": "the empty answer when d > tau",
            "threshold": "per seed and epoch, the tau that maximises validation SQuAD-v2 F1 "
            "over all languages (ties: the lower tau)",
            "epoch": "per seed, the epoch with the highest validation F1 at its tau",
            "gold": "the answer string if answerable, else the empty string",
            "cross_fitted": f"{CROSS_FIT_FOLDS} folds of validation questions (seed "
            f"{CROSS_FIT_SEED}); each fold is predicted with the tau of the other",
            "subsets": {
                TE_UNSEEN: {
                    "description": "Telugu validation rows whose question does not occur "
                    "verbatim in the training split",
                    "n": int(subsets[TE_UNSEEN].sum()),
                    "n_unanswerable": int((subsets[TE_UNSEEN] & ~gold_answerable).sum()),
                }
            },
        },
        "xlmr": {
            "model": first["config"]["model"],
            "revision": first["config"]["revision"],
            "config": first["config"],
            "per_seed": per_seed,
            **mean_sd("validation"),
            **mean_sd("tau_zero"),
            **mean_sd("cross_fitted"),
            **mean_sd("forced_span"),
        },
        "pipeline": {
            "description": "the Part 2 polar rule abstains; otherwise the Part 3 labeller's "
            "best non-empty span (seeds 0-2, retrained with the recorded settings)",
            "labeller_reproduction": labeller["reproduced"],
            "per_seed": {seed: records(r) for seed, r in zip(SEEDS, pipeline_reports, strict=True)},
            "validation_mean": records(pipeline_mean),
            "validation_sd": records(pipeline_sd),
            "labeller_forced_span_mean": records(forced_mean),
            "labeller_forced_span_sd": records(forced_sd),
        },
        "empty": {"validation": records(report([""] * len(gold)))},
        "abstention_comparison": comparison,
        "abstention_comparison_macro_f1_tuned": macro_tuned_summary,
        "answerability_reports": {
            name: records(answerability_report(gold_answerable, v, langs, subsets=subsets))
            for name, v in classifiers.items()
            if name in ("rule", "logistic", "bilstm_seed0")
        },
        "error_analysis": {
            "seed": 0,
            "sample_seed": ERROR_SAMPLE_SEED,
            "per_language_and_kind": ERRORS_PER_CELL,
            "error_counts": error_counts,
            "sampled_rows": rows,
        },
        "training": {
            "n_train_examples": first["data"]["n_train_examples"],
            "n_validation_examples": first["data"]["n_validation_examples"],
            "windows": first["data"]["windows"],
            "updates_per_epoch": first["data"]["updates_per_epoch"],
            "seeds": list(SEEDS),
            "hardware": {
                seed: {
                    "gpu": run["environment"]["gpu"],
                    "python": run["environment"]["python"],
                    "versions": run["environment"]["versions"],
                }
                for seed, run in runs.items()
            },
        },
        "evaluate_seconds": round(perf_counter() - started),
        "environment": environment_info(),
    }

    pd.set_option("display.width", 200)
    show = ["lang", "n", "em", "f1", "em_ans", "f1_ans", "em_unans", "macro_f1"]
    for name, frame in (
        ("XLM-R, tuned tau (mean)", aggregate_reports(reports["validation"])[0]),
        ("XLM-R, tau 0 (mean)", aggregate_reports(reports["tau_zero"])[0]),
        ("XLM-R, cross-fitted tau (mean)", aggregate_reports(reports["cross_fitted"])[0]),
        ("Rule + labeller (mean)", pipeline_mean),
    ):
        print(f"\n== {name}")
        print(frame[show].round(3).to_string(index=False))
    print("\n== Forced spans, Part 3 code (XLM-R | labeller)")
    forced_columns = ["lang", "em_ans", "tok_f1"]
    xlmr_forced = aggregate_reports(reports["forced_span"])[0][forced_columns]
    both = xlmr_forced.merge(forced_mean[forced_columns], on="lang", suffixes=("", "_labeller"))
    print(both.round(3).to_string(index=False))
    squad_forced = [per_seed[s]["forced_span_squad_em_ans"] for s in SEEDS]
    print(f"SQuAD-v2 EM of XLM-R's forced spans: {squad_forced}")
    print("\n== Macro-F1 with every threshold tuned for macro-F1 (cross-fitted)")
    for name in ("logistic", "xlmr_mean", "bilstm_mean"):
        frame = pd.DataFrame(macro_tuned_summary[name])
        print(name, dict(zip(frame["lang"], frame["macro_f1"].round(3), strict=True)))
    for seed in SEEDS:
        print(f"seed {seed} McNemar: {macro_comparison[seed]['mcnemar']}")
    print(f"\nErrors: {error_counts}")

    RESULTS_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_error_sample(rows, kind_of, validation, seen, selected[0], gold, columns)
    write_tables(summary)
    print(f"\nWrote {RESULTS_JSON.relative_to(ROOT)}, {ERROR_SAMPLE.relative_to(ROOT)}, tables")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train", help="fine-tune one seed (GPU)")
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--out", type=Path, default=None, help="directory for results and model")
    run.add_argument("--device", default=None, help="torch device (default: mps, cuda, cpu)")
    run.add_argument("--smoke", action="store_true", help="small fixed sample, one epoch")
    run.add_argument("--code-commit", default=None, help="commit the wheel was built from")
    run.add_argument("--no-checkpoint", action="store_true", help="do not save the model")
    run.add_argument(
        "--questions", type=Path, default=None, help="Part 7: translations JSON to train on"
    )
    score = commands.add_parser("evaluate", help="score the Colab outputs (local, CPU)")
    score.add_argument(
        "--table-only", action="store_true", help="re-render the tables from the results JSON"
    )
    args = parser.parse_args(argv)
    if args.command == "train":
        if args.out is None and not args.smoke:
            parser.error("train needs --out (or --smoke)")
        train(
            args.seed,
            args.out,
            args.device or pick_device(),
            args.smoke,
            args.code_commit,
            save=not args.no_checkpoint,
            questions=args.questions,
        )
    elif args.table_only:
        write_tables(json.loads(RESULTS_JSON.read_text("utf-8")))
    else:
        evaluate()


if __name__ == "__main__":
    main(sys.argv[1:])
