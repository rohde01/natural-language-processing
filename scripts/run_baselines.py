#!/usr/bin/env python
"""Evaluate the Part 2 answerability baselines under the shared protocol.

Fits the majority class on the training split, applies the rule-based classifier
(and its lexical-cue variant) to the validation split, and writes

    results/part2-baselines.json    validation and training-split results per language
                                    + all, per-rule firing diagnostics and the
                                    environment

The report's answerability table (Table 3) is written by
``scripts/run_learned_answerability.py``, which recomputes these deterministic baselines
next to the Part 5 classifiers so that the whole table comes from one run.

Run from the repository root:

    uv run python scripts/run_baselines.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from nlpproj.baselines import MajorityClassAnswerability, RuleBasedAnswerability
from nlpproj.data import LANGS, SPLITS, load_frames
from nlpproj.evaluation import answerability_report
from nlpproj.repro import environment_info

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

MODELS = {
    "Majority": None,
    "Rule (polar)": RuleBasedAnswerability(lexical_cues=False),
    "Rule (polar + lexical)": RuleBasedAnswerability(lexical_cues=True),
}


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


def main() -> None:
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
    # report's table shows the majority class and the polar rule only.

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
    print(f"\nWrote {RESULTS.relative_to(ROOT)}/part2-baselines.json")


if __name__ == "__main__":
    main()
