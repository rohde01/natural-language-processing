#!/usr/bin/env python
"""Evaluate the Part 2 answerability baselines under the shared protocol.

Fits the majority class on the training split, applies the rule-based classifier
(and its lexical-cue variant) to the validation split, and writes

    report/tables/answerability-baselines.tex   validation results of the majority class
                                                 and the polar rule, per language + all
    results/part2-baselines.json                the same numbers, training-split
                                                 numbers for reference, per-rule firing
                                                 diagnostics and the environment

Run from the repository root:

    uv run python scripts/run_baselines.py

To change only how the table looks, re-render it from the existing JSON (no dataset
download, and the recorded run stays as it is):

    uv run python scripts/run_baselines.py --table-only
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from nlpproj.baselines import MajorityClassAnswerability, RuleBasedAnswerability
from nlpproj.data import LANGS, SPLITS, load_frames
from nlpproj.evaluation import answerability_report, answerability_table_latex
from nlpproj.repro import environment_info

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "report" / "tables"
RESULTS = ROOT / "results"

MODELS = {
    "Majority": None,
    "Rule (polar)": RuleBasedAnswerability(lexical_cues=False),
    "Rule (polar + lexical)": RuleBasedAnswerability(lexical_cues=True),
}
TABLE_MODELS = ("Majority", "Rule (polar)")


def rule_diagnostics(rule: RuleBasedAnswerability, frame: pd.DataFrame) -> list[dict[str, object]]:
    """How often each rule fired per language, and how often it was right."""
    decisions = rule.decisions(
        frame["question"].tolist(), frame["context"].tolist(), frame["lang"].tolist()
    )
    counts: Counter[tuple[str, str, bool]] = Counter()
    for decision, lang, label in zip(decisions, frame["lang"], frame["answerable"], strict=True):
        counts[(lang, decision.reason, bool(label))] += 1
    rows = []
    for lang in LANGS:
        reasons = {reason for (lg, reason, _) in counts if lg == lang}
        for reason in sorted(reasons):
            fired = counts[(lang, reason, True)] + counts[(lang, reason, False)]
            rows.append(
                {
                    "lang": lang,
                    "reason": reason,
                    "fired": fired,
                    "gold_unanswerable": counts[(lang, reason, False)],
                    "gold_answerable": counts[(lang, reason, True)],
                }
            )
    return rows


def write_table(validation_reports: dict[str, pd.DataFrame]) -> None:
    TABLES.mkdir(exist_ok=True)
    (TABLES / "answerability-baselines.tex").write_text(
        answerability_table_latex(validation_reports, generated_by="scripts/run_baselines.py"),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="re-render the table from results/part2-baselines.json",
    )
    if parser.parse_args().table_only:
        summary = json.loads((RESULTS / "part2-baselines.json").read_text("utf-8"))
        write_table(
            {name: pd.DataFrame(summary["results"][name]["validation"]) for name in TABLE_MODELS}
        )
        print("Wrote report/tables/answerability-baselines.tex from results/part2-baselines.json")
        return

    frames = load_frames(SPLITS, LANGS)
    train, validation = frames["train"], frames["validation"]

    majority = MajorityClassAnswerability().fit(train["answerable"].astype(bool))
    print(f"Majority class from training split: answerable={majority.majority} {majority.counts}")

    reports: dict[str, dict[str, pd.DataFrame]] = {}
    for name, rule in MODELS.items():
        reports[name] = {}
        for split, frame in (("train", train), ("validation", validation)):
            if rule is None:
                predictions = majority.predict(len(frame))
            else:
                predictions = rule.predict(
                    frame["question"].tolist(), frame["context"].tolist(), frame["lang"].tolist()
                )
            reports[name][split] = answerability_report(
                frame["answerable"].astype(bool).tolist(), predictions, frame["lang"].tolist()
            )

    RESULTS.mkdir(exist_ok=True)
    # The lexical-cue variant changes four Korean predictions and nothing else, so the
    # table shows the majority class and the polar rule only.
    write_table({name: reports[name]["validation"] for name in TABLE_MODELS})

    diagnostics = {
        name: {
            split: rule_diagnostics(rule, frame)
            for split, frame in (("train", train), ("validation", validation))
        }
        for name, rule in MODELS.items()
        if rule is not None
    }
    summary = {
        "majority_class": {"answerable": majority.majority, "train_counts": dict(majority.counts)},
        "results": {
            name: {split: rep.to_dict("records") for split, rep in by_split.items()}
            for name, by_split in reports.items()
        },
        "rule_diagnostics": diagnostics,
        "environment": environment_info(),
    }
    (RESULTS / "part2-baselines.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )

    pd.set_option("display.width", 200)
    for name, by_split in reports.items():
        print(f"\n== {name} (validation)")
        print(by_split["validation"].round(3).to_string(index=False))
    for name, by_split in diagnostics.items():
        print(f"\n== {name}: rule firing on validation")
        print(pd.DataFrame(by_split["validation"]).to_string(index=False))
    print(f"\nWrote {TABLES.relative_to(ROOT)}/ and {RESULTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
