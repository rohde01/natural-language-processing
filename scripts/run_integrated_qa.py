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
``results/part6-colab/``. It chooses the thresholds, computes every reported number and
writes the tables (see :func:`evaluate`).

A check of the whole training step on a small fixed sample (on MPS here), which writes
nothing unless ``--out`` is given:

    uv run python scripts/run_integrated_qa.py train --seed 0 --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from nlpproj.data import DATASET_ID, LANGS, SPLITS, load_frames
from nlpproj.evaluation import apply_threshold, best_threshold, qa_scores, squad_gold
from nlpproj.integrated_qa import (
    QAConfig,
    build_windows,
    check_pair_layout,
    decode,
    example_digest,
    load_model,
    load_tokenizer,
    outputs_to_json,
    predict_logits,
    tokenize,
    train_epochs,
    updates_per_epoch,
    window_statistics,
)
from nlpproj.repro import environment_info, pick_device

ROOT = Path(__file__).resolve().parent.parent
COLAB_RESULTS = ROOT / "results" / "part6-colab"

SEEDS = (0, 1, 2)
SMOKE_TRAIN, SMOKE_VALIDATION = 96, 48  # fixed samples (random_state=0) for --smoke


def seed_file(out: Path, seed: int) -> Path:
    return out / f"part6-seed{seed}.json"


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
    seed: int, out: Path | None, device: str, smoke: bool, code_commit: str | None, save: bool
) -> None:
    started = perf_counter()
    make_deterministic(device)
    config = QAConfig(epochs=1) if smoke else QAConfig()
    frames = load_frames(SPLITS, LANGS)
    train_frame, validation = frames["train"], frames["validation"]
    if smoke:
        train_frame = train_frame.sample(SMOKE_TRAIN, random_state=0).reset_index(drop=True)
        validation = validation.sample(SMOKE_VALIDATION, random_state=0).reset_index(drop=True)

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
        data[split] = tokenize(tokenizer, frame["question"], frame["context"], config.max_question)
        windows[split] = build_windows(data[split], config, cls_id, sep_id, **labels)
        stats[split] = window_statistics(windows[split], data[split], *labels.values())
        print(f"{split}: {stats[split]}")

    model = load_model(config, seed)
    gold = gold_answers(validation)
    contexts = validation["context"].tolist()
    record = {
        "part": 6,
        "dataset": DATASET_ID,
        "languages": list(LANGS),
        "smoke_test": smoke,
        "seed": seed,
        "config": asdict(config),
        "code": {"git_commit": code_commit, "script": Path(__file__).name},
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
            seed_file(out, seed).write_text(json.dumps(record) + "\n", encoding="utf-8")

    if device == "cuda":
        record["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if save and out is not None and best[2] is not None:
        selected = record["epochs"][best[1] - 1]
        model.load_state_dict(best[2])
        checkpoint = out / f"checkpoint-seed{seed}"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        frozen = {
            "seed": seed,
            "epoch": best[1],
            "tau": selected["best_tau"],
            "config": asdict(config),
        }
        (checkpoint / "part6-frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
        record["checkpoint"] = checkpoint.name
    record["total_script_seconds"] = round(perf_counter() - started)
    seconds = record["total_script_seconds"]
    print(f"Selected epoch {best[1]} (validation F1 {best[0]:.4f}); {seconds}s")
    if out is None:
        print("Smoke test: nothing written." if smoke else "No --out: nothing written.")
        return
    seed_file(out, seed).write_text(json.dumps(record) + "\n", encoding="utf-8")
    print(f"Wrote {seed_file(out, seed)}")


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
        )


if __name__ == "__main__":
    main(sys.argv[1:])
