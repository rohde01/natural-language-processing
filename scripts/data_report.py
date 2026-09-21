#!/usr/bin/env python
"""Produce the Part 2 data report: LaTeX tables for the report and a JSON summary.

Writes
    report/tables/data-stats.tex           item 1, word-level lengths
    report/tables/data-stats-subwords.tex  item 1, XLM-R subword lengths
    report/tables/question-tokens.tex      item 2, token / gloss / count per language
    results/part2-data-report.json         everything, plus validation questions seen
                                           verbatim in training, and the environment

Run from the repository root:

    uv run python scripts/data_report.py

To change only how the tables look, re-render them from the existing JSON (no
dataset download, and the recorded run stays as it is):

    uv run python scripts/data_report.py --table-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

from nlpproj.data import DATASET_ID, LANGS, SPLITS, load_frames
from nlpproj.data_report import (
    LengthStats,
    fraction_over_length,
    overall_summary,
    questions_seen_in_training,
    split_language_stats,
    stats_table_latex,
    top_question_tokens,
    top_tokens_table_latex,
    verify_offsets,
)
from nlpproj.repro import environment_info

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "report" / "tables"
RESULTS = ROOT / "results"

# The subword tokeniser we expect to fine-tune in Part 6; its lengths tell us how
# often a context will exceed the 512-token window.
SUBWORD_MODEL = "xlm-roberta-base"


def write_tables(stats: pd.DataFrame, top: dict[str, list[tuple[str, int]]]) -> None:
    TABLES.mkdir(exist_ok=True)
    # Overall counts and answerable shares are in the report text, so Table 1 has only
    # the per-language rows (the subword table, not in the report, keeps them).
    (TABLES / "data-stats.tex").write_text(
        stats_table_latex(stats, include_all=False), encoding="utf-8"
    )
    (TABLES / "data-stats-subwords.tex").write_text(
        stats_table_latex(stats, length_unit="subwords"), encoding="utf-8"
    )
    (TABLES / "question-tokens.tex").write_text(top_tokens_table_latex(top), encoding="utf-8")


def tables_from_json(
    summary: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, list[tuple[str, int]]]]:
    """Rebuild the inputs of :func:`write_tables` from ``part2-data-report.json``."""
    rows = [
        {
            key: LengthStats(**value) if isinstance(value, dict) else value
            for key, value in row.items()
        }
        for row in summary["by_split_and_language"]
    ]
    top = {
        lang: [(token, count) for token, count in tokens]
        for lang, tokens in summary["top_question_tokens"].items()
    }
    return pd.DataFrame(rows), top


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="re-render report/tables/ from the existing results JSON",
    )
    args = parser.parse_args()
    if args.table_only:
        summary = json.loads((RESULTS / "part2-data-report.json").read_text("utf-8"))
        write_tables(*tables_from_json(summary))
        print(f"Wrote {TABLES.relative_to(ROOT)}/ from results/part2-data-report.json")
        return

    frames = load_frames(SPLITS, LANGS)
    subword = AutoTokenizer.from_pretrained(SUBWORD_MODEL)

    def subword_tokenize(text: str) -> list[int]:
        return subword(text, add_special_tokens=False)["input_ids"]

    stats = split_language_stats(frames, subword_tokenizer=subword_tokenize)
    top = top_question_tokens(frames["train"], k=args.top_k)
    offsets = {split: verify_offsets(frame) for split, frame in frames.items()}
    reuse = questions_seen_in_training(frames)
    # 512 minus room for special tokens; the exact budget depends on the Part 6 setup.
    over_limit = {
        split: fraction_over_length(frame, subword_tokenize, 509) for split, frame in frames.items()
    }

    write_tables(stats, top)
    RESULTS.mkdir(exist_ok=True)

    def row_to_json(row: dict[str, object]) -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in row.items():
            if hasattr(value, "median"):
                out[key] = {"median": value.median, "q1": value.q1, "q3": value.q3}
            elif hasattr(value, "item"):
                out[key] = value.item()
            else:
                out[key] = value
        return out

    summary = {
        "dataset": DATASET_ID,
        "languages": list(LANGS),
        "subword_tokenizer": SUBWORD_MODEL,
        "overall": overall_summary(stats),
        "by_split_and_language": [row_to_json(r) for r in stats.to_dict("records")],
        "top_question_tokens": {lang: [list(t) for t in toks] for lang, toks in top.items()},
        "fraction_over_509_subwords": over_limit,
        "validation_questions_seen_in_training": reuse,
        "offset_verification": {
            split: {"checked": check.checked, "failures": list(check.failures)}
            for split, check in offsets.items()
        },
        "environment": environment_info(),
    }
    (RESULTS / "part2-data-report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(stats.to_string())
    print()
    for lang, tokens in top.items():
        print(lang, tokens)
    print()
    for split, check in offsets.items():
        print(f"{split}: {check.checked} answerable offsets checked, {check.n_failures} failures")
    for split, fractions in over_limit.items():
        print(f"{split}: share of question+context over 509 subwords: {fractions}")
    print()
    print(pd.DataFrame(reuse).to_string(index=False))
    print(f"\nWrote {TABLES.relative_to(ROOT)}/ and {RESULTS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
