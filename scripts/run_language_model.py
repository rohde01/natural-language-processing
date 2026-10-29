#!/usr/bin/env python
"""Part 4: an n-gram language model of one language's questions.

The description (revised 18 September 2026) asks the group to choose one language and
each member to analyse one model configuration of it, with the same questions,
tokenisation, vocabulary and unknown-token strategy. We chose Telugu; one run fits every
model being compared (uniform, unigram and Kneser-Ney of orders 1-4):

    uv run python scripts/run_language_model.py --lang te --member kvb125

An Arabic run (``--lang ar``), made under the 1 September description, still writes its
own results file but no longer enters the report table.

It trains on the distinct training questions of that language only and writes

    results/part4-language-model-<lang>.json   counts; the cross-validation grid;
                                             validation perplexity and OOV rate of every
                                             model, on all distinct validation questions
                                             and on those not seen in training;
                                             diagnostics for inspecting the model; the
                                             selected model's score for every distinct
                                             validation question; training time; the
                                             environment
    report/tables/language-models.tex        the rows of the group language (GROUP_LANG)

Steps (the models are in nlpproj.language_model):

1. Tokenise the distinct questions with ``lm_tokenize``.
2. Choose the Kneser-Ney order (1-4) by 5-fold cross-validation on the training
   questions: the lowest order within 1% of the best mean held-out perplexity. The
   validation questions play no part in the choice.
3. Fit the uniform and unigram baselines and every Kneser-Ney order on all training
   questions, with one vocabulary: training types seen at least twice.
4. Score the distinct validation questions with every model, and inspect the selected
   one: per-question perplexity, the highest and lowest, perplexity of questions seen
   verbatim in training against unseen ones, of answerable against unanswerable rows,
   and how much of the surprisal falls on unknown tokens and on the question end.

Everything is deterministic (the folds use a fixed seed) and takes seconds on a CPU.

To re-render only the table from the existing results files:

    uv run python scripts/run_language_model.py --table-only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from nlpproj.data import DATASET_ID, LANG_NAMES, LANGS, SPLITS, load_frames
from nlpproj.language_model import (
    BOS,
    EOS,
    MIN_COUNT,
    QUESTION_MARKS,
    UNK,
    KneserNeyLM,
    UniformLM,
    UnigramLM,
    Vocabulary,
    cross_validate,
    distinct,
    language_model_table_latex,
    lm_tokenize,
    perplexity,
    select_order,
)
from nlpproj.repro import environment_info

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "report" / "tables"
RESULTS = ROOT / "results"

ORDERS = (1, 2, 3, 4)
N_FOLDS = 5
CV_SEED = 0
TOLERANCE = 0.01  # prefer the lower order when within 1% of the best
N_EXTREMES = 10  # highest- and lowest-perplexity questions to list
MIN_GROUP = 5  # smallest group of questions sharing an opening or last word to report
GROUP_LANG = "te"  # the one language the group's models are compared on


def results_path(lang: str) -> Path:
    return RESULTS / f"part4-language-model-{lang}.json"


@dataclass(frozen=True)
class Scored:
    """One validation question under the selected model."""

    question: str
    tokens: tuple[str, ...]  # the LM tokens, then </s>
    unknown: tuple[bool, ...]  # mapped to <unk>
    logprobs: tuple[float, ...]  # natural log, one per token

    @property
    def perplexity(self) -> float:
        return perplexity(self.logprobs)

    def category(self, i: int) -> str:
        """``end`` for </s> and question marks, ``unk`` for unknown tokens, else ``other``."""
        if self.tokens[i] == EOS or self.tokens[i] in QUESTION_MARKS:
            return "end"
        return "unk" if self.unknown[i] else "other"

    def opening(self) -> str:
        """The first two tokens, where interrogative frames such as "what is" sit."""
        return " ".join(self.tokens[:2])

    def last_word(self) -> str:
        words = [t for t in self.tokens[:-1] if t not in QUESTION_MARKS]
        return words[-1] if words else ""


def score(question: str, tokens: list[str], model, vocabulary: Vocabulary) -> Scored:
    return Scored(
        question=question,
        tokens=(*tokens, EOS),
        unknown=(*(not vocabulary.is_known(t) for t in tokens), False),
        logprobs=tuple(model.token_logprobs(tokens)),
    )


def pooled(items: list[Scored]) -> float:
    return perplexity(lp for item in items for lp in item.logprobs)


# --------------------------------------------------------------------------------------
# Diagnostics of the selected model
# --------------------------------------------------------------------------------------


def token_categories(items: list[Scored]) -> dict[str, dict[str, float]]:
    """Share of tokens and of total surprisal per category, and per-category perplexity."""
    tokens: dict[str, int] = defaultdict(int)
    surprisal: dict[str, float] = defaultdict(float)
    for item in items:
        for i, lp in enumerate(item.logprobs):
            tokens[item.category(i)] += 1
            surprisal[item.category(i)] -= lp
    n, total = sum(tokens.values()), sum(surprisal.values())
    return {
        cat: {
            "tokens": tokens[cat],
            "token_share": tokens[cat] / n,
            "surprisal_share": surprisal[cat] / total,
            "perplexity": math.exp(surprisal[cat] / tokens[cat]),
        }
        for cat in ("end", "unk", "other")
        if tokens[cat]
    }


def by_answerability(
    scored: dict[str, Scored], validation: pd.DataFrame, seen: set[str]
) -> dict[str, dict[str, object]]:
    """Per validation row: pooled perplexity by label, and how well it ranks the labels.

    Answerability belongs to a row (question plus passage), so each row contributes its
    question's tokens. ``auc_unanswerable`` is the ROC AUC of the question's perplexity
    as a score for "unanswerable": above 0.5 when unanswerable rows have the higher
    perplexity, below when they have the lower.
    """
    out: dict[str, dict[str, object]] = {}
    for subset in ("all", "unseen"):
        rows = validation if subset == "all" else validation[~validation["question"].isin(seen)]
        labels = rows["answerable"].astype(bool).to_numpy()
        items = [scored[q] for q in rows["question"]]
        entry: dict[str, object] = {"rows": len(rows), "unanswerable_rows": int((~labels).sum())}
        for name, mask in (("answerable", labels), ("unanswerable", ~labels)):
            chosen = [item for item, keep in zip(items, mask, strict=True) if keep]
            entry[f"perplexity_{name}"] = pooled(chosen) if chosen else None
            entry[f"median_question_perplexity_{name}"] = (
                float(np.median([item.perplexity for item in chosen])) if chosen else None
            )
        if 0 < (~labels).sum() < len(labels):
            entry["auc_unanswerable"] = float(
                roc_auc_score(~labels, [math.log(item.perplexity) for item in items])
            )
        out[subset] = entry
    return out


def word_groups(items: list[Scored], key) -> list[dict[str, object]]:
    """Questions grouped by their first token, opening or last word, largest groups first."""
    groups: dict[str, list[Scored]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return [
        {"word": word, "questions": len(members), "perplexity": pooled(members)}
        for word, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        if len(members) >= MIN_GROUP
    ]


def question_record(item: Scored, rows: pd.DataFrame, seen: set[str]) -> dict[str, object]:
    mine = rows[rows["question"] == item.question]
    return {
        "question": item.question,
        "perplexity": round(item.perplexity, 3),
        "seen_in_train": item.question in seen,
        "rows": len(mine),
        "unanswerable_rows": int((~mine["answerable"].astype(bool)).sum()),
        "tokens": list(item.tokens),
        "logprobs": [round(lp, 4) for lp in item.logprobs],
        "unknown": [i for i, unk in enumerate(item.unknown) if unk],
    }


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------


def dump(summary: dict[str, object]) -> str:
    """Indented JSON, except one line per question record so the file stays small."""
    body = dict(summary)
    questions = body.pop("questions")
    text = json.dumps({**body, "questions": "@QUESTIONS@"}, ensure_ascii=False, indent=2)
    lines = ",\n".join("    " + json.dumps(q, ensure_ascii=False) for q in questions)
    return text.replace('"@QUESTIONS@"', "[\n" + lines + "\n  ]") + "\n"


def write_table() -> list[str]:
    summaries = []
    path = results_path(GROUP_LANG)
    if path.exists():
        summaries.append(json.loads(path.read_text("utf-8")))
    TABLES.mkdir(exist_ok=True)
    (TABLES / "language-models.tex").write_text(
        language_model_table_latex(summaries, generated_by="scripts/run_language_model.py"),
        encoding="utf-8",
    )
    return [summary["lang"] for summary in summaries]


def show(item: Scored) -> str:
    """A question with each token's probability, for reading in a terminal."""
    parts = [
        f"{token}{'*' if unk else ''}:{math.exp(lp):.2f}"
        for token, unk, lp in zip(item.tokens, item.unknown, item.logprobs, strict=True)
    ]
    return f"{item.perplexity:8.1f}  " + " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lang", choices=LANGS)
    parser.add_argument(
        "--member", help="created_by identifier of the member responsible for this language"
    )
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="re-render report/tables/language-models.tex from the existing results files",
    )
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # Arabic, Korean and Telugu on a Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    if args.table_only:
        langs = write_table()
        print(f"Wrote report/tables/language-models.tex for {', '.join(langs) or 'no language'}")
        return
    if not args.lang or not args.member:
        parser.error("--lang and --member are required unless --table-only is given")

    started = perf_counter()
    frames = load_frames(SPLITS, [args.lang])
    train, validation = frames["train"], frames["validation"]
    train_questions = distinct(train["question"])
    valid_questions = distinct(validation["question"])
    seen = set(train_questions)
    train_tokens = [lm_tokenize(q) for q in train_questions]
    valid_tokens = {q: lm_tokenize(q) for q in valid_questions}

    t0 = perf_counter()
    cv = cross_validate(train_tokens, ORDERS, n_folds=N_FOLDS, seed=CV_SEED, min_count=MIN_COUNT)
    cv_seconds = perf_counter() - t0
    selected = select_order(cv, TOLERANCE)

    vocabulary = Vocabulary.fit(train_tokens, MIN_COUNT)
    models = {"uniform": UniformLM(), "unigram": UnigramLM()}
    models |= {f"kn{k}": KneserNeyLM(k) for k in ORDERS}
    fit_seconds = {}
    for name, model in models.items():
        t0 = perf_counter()
        model.fit(train_tokens, vocabulary)
        fit_seconds[name] = perf_counter() - t0

    def evaluate(questions: list[str], tokens_of) -> dict[str, object]:
        tokens = [tokens_of(q) for q in questions]
        n_words = sum(len(t) for t in tokens)
        return {
            "n_questions": len(questions),
            "n_word_tokens": n_words,
            "n_predicted_tokens": n_words + len(questions),
            "oov_rate": sum(not vocabulary.is_known(w) for t in tokens for w in t) / n_words,
            "perplexity": {
                name: perplexity(lp for t in tokens for lp in model.token_logprobs(t))
                for name, model in models.items()
            },
        }

    subsets = {
        "all": valid_questions,
        "unseen": [q for q in valid_questions if q not in seen],
        "seen": [q for q in valid_questions if q in seen],
    }
    results = {
        subset: evaluate(questions, valid_tokens.__getitem__)
        for subset, questions in subsets.items()
        if questions
    }
    train_lookup = dict(zip(train_questions, train_tokens, strict=True))
    training_fit = evaluate(train_questions, train_lookup.__getitem__)

    chosen = models[f"kn{selected}"]
    scored = {q: score(q, valid_tokens[q], chosen, vocabulary) for q in valid_questions}
    items = list(scored.values())
    ranked = sorted(items, key=lambda item: item.perplexity)
    diagnostics = {
        "token_categories": token_categories(items),
        "seen_in_train": {
            name: {"questions": len(qs), "perplexity": pooled([scored[q] for q in qs])}
            for name, qs in (("seen", subsets["seen"]), ("unseen", subsets["unseen"]))
            if qs
        },
        "answerability": by_answerability(scored, validation, seen),
        "unk_first": {
            # How cheap a rare word is at the start of a question, where names often sit.
            "probability": chosen.prob(UNK, [BOS] * (selected - 1)),
            "training_share": sum(bool(t) and not vocabulary.is_known(t[0]) for t in train_tokens)
            / len(train_tokens),
        },
        "first_token": word_groups(items, lambda item: item.tokens[0]),
        "opening": word_groups(items, Scored.opening),
        "last_word": word_groups(items, Scored.last_word),
        "lowest_perplexity": [q.question for q in ranked[:N_EXTREMES]],
        "highest_perplexity": [q.question for q in ranked[::-1][:N_EXTREMES]],
    }

    train_counts = pd.Series([t for tokens in train_tokens for t in tokens]).value_counts()
    summary: dict[str, object] = {
        "dataset": DATASET_ID,
        "lang": args.lang,
        "member": args.member,
        "config": {
            "tokenisation": "nlpproj.language_model.lm_tokenize: project tokeniser after "
            "deleting Unicode Cf characters; Latin case-folded; punctuation kept",
            "unit": "distinct questions",
            "sequence": "<s> padding, </s> predicted and counted",
            "min_count": MIN_COUNT,
            "smoothing": "interpolated Kneser-Ney, D_k = n1/(n1+2 n2) per order",
            "orders": list(ORDERS),
            "cv_folds": N_FOLDS,
            "cv_seed": CV_SEED,
            "selection": f"lowest order within {TOLERANCE:.0%} of the best mean CV perplexity",
        },
        "data": {
            "train_rows": len(train),
            "train_questions": len(train_questions),
            "train_word_tokens": int(train_counts.sum()),
            "train_types": len(train_counts),
            "train_singleton_types": int((train_counts == 1).sum()),
            "validation_rows": len(validation),
            "validation_questions": len(valid_questions),
            "validation_seen_questions": len(subsets["seen"]),
            "validation_seen_rows": int(validation["question"].isin(seen).sum()),
        },
        "vocabulary": {"known_types": len(vocabulary.types), "size": len(vocabulary)},
        "cross_validation": {
            "perplexity": {str(k): v for k, v in cv.items()},
            "mean": {str(k): float(np.mean(v)) for k, v in cv.items()},
            "selected_order": selected,
            "seconds": round(cv_seconds, 2),
        },
        "validation": results,
        "training_questions": training_fit,
        "selected_model": {
            "name": f"kn{selected}",
            "discounts": chosen.discounts[1:],
            "fit_seconds": {name: round(s, 3) for name, s in fit_seconds.items()},
        },
        "diagnostics": diagnostics,
        "total_script_seconds": round(perf_counter() - started, 1),
        "environment": environment_info(),
        "questions": [question_record(item, validation, seen) for item in items],
    }
    RESULTS.mkdir(exist_ok=True)
    results_path(args.lang).write_text(dump(summary), encoding="utf-8")
    langs = write_table()

    name = LANG_NAMES[args.lang]
    print(
        f"{name}: {len(train_questions)} distinct training questions "
        f"({summary['data']['train_word_tokens']} tokens), {len(valid_questions)} distinct "
        f"validation questions ({len(subsets['seen'])} seen in training); |V| = {len(vocabulary)}"
    )
    print("CV perplexity:", {k: round(float(np.mean(v)), 2) for k, v in cv.items()})
    print(f"Selected order: {selected}")
    for subset, result in results.items():
        pp = {k: round(v, 2) for k, v in result["perplexity"].items()}
        print(f"validation/{subset}: n={result['n_questions']} OOV={result['oov_rate']:.3f} {pp}")
    print("training questions:", {k: round(v, 2) for k, v in training_fit["perplexity"].items()})
    shown = {k: v for k, v in diagnostics.items() if not k.endswith("_perplexity")}
    print(json.dumps(shown, ensure_ascii=False, indent=1))
    print(f"\nLowest perplexity (* = <unk>), kn{selected}:")
    for item in ranked[:N_EXTREMES]:
        print(("S " if item.question in seen else "  ") + show(item))
    print("\nHighest perplexity:")
    for item in ranked[::-1][:N_EXTREMES]:
        print(("S " if item.question in seen else "  ") + show(item))
    print(
        f"\nWrote {results_path(args.lang).relative_to(ROOT)} and the table for {', '.join(langs)}"
    )


if __name__ == "__main__":
    main()
