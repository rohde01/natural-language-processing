#!/usr/bin/env python
"""Part 7, extension A: translate every question into English with NLLB-200.

Translates each distinct Arabic, Korean and Telugu question of the training and
validation splits (:mod:`nlpproj.translation`; beam search, fixed settings) and writes

    results/part7-translations.json   the model, revision and decoding settings; counts
                                       and timings per language; the environment; and
                                       every translation, as lang -> question -> English

The QA model is then fine-tuned on the translations exactly as in Part 6:

    python run_integrated_qa.py train --seed 0 --questions part7-translations.json ...

    uv run python scripts/translate_questions.py            # all questions (MPS: minutes)
    uv run python scripts/translate_questions.py --smoke    # 8 per language, writes nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from nlpproj.data import DATASET_ID, LANGS, SPLITS, load_frames
from nlpproj.repro import environment_info, pick_device
from nlpproj.translation import (
    FLORES,
    TARGET,
    TranslationConfig,
    distinct_questions,
    load_translator,
    translate,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "part7-translations.json"
SMOKE_PER_LANGUAGE = 8


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default=None, help="torch device (default: mps, cuda, cpu)")
    parser.add_argument("--smoke", action="store_true", help="a few questions, writes nothing")
    args = parser.parse_args(argv)
    device = args.device or pick_device()
    config = TranslationConfig()

    frames = load_frames(SPLITS, LANGS)
    questions = [q for split in SPLITS for q in frames[split]["question"]]
    langs = [lang for split in SPLITS for lang in frames[split]["lang"]]
    groups = distinct_questions(questions, langs)
    if args.smoke:
        groups = {lang: group[:SMOKE_PER_LANGUAGE] for lang, group in groups.items()}

    t0 = perf_counter()
    tokenizer, model = load_translator(config, device)
    load_seconds = perf_counter() - t0
    translations, per_language = {}, {}
    for lang, group in groups.items():
        t0 = perf_counter()
        translations[lang] = dict(
            zip(group, translate(group, lang, tokenizer, model, config, device), strict=True)
        )
        seconds = perf_counter() - t0
        per_language[lang] = {
            "source": FLORES[lang],
            "n_distinct_questions": len(group),
            "seconds": round(seconds, 1),
        }
        print(f"{lang}: {len(group)} questions in {seconds:.0f}s")
        for question in group[:3]:
            print(f"  {question}  ->  {translations[lang][question]}")
    if args.smoke:
        print("Smoke test: nothing written.")
        return

    record = {
        "part": 7,
        "dataset": DATASET_ID,
        "splits": list(SPLITS),
        "languages": list(LANGS),
        "config": asdict(config),
        "target": TARGET,
        "device": device,
        "model_load_seconds": round(load_seconds, 1),
        "per_language": per_language,
        "environment": environment_info(),
        "translations": translations,
    }
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
