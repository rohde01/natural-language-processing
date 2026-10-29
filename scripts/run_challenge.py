#!/usr/bin/env python3
"""Part 8: the frozen systems of Parts 2-7 on the paired challenge set.

The protocol (systems, thresholds, metrics, predictions) is fixed in
``docs/part8-predictions.md``, committed before the set was written. Three commands:

    uv run python scripts/run_challenge.py contexts       # while authoring: TyDi overlap
    uv run python scripts/run_challenge.py check-frozen   # before the set is run
    uv run python scripts/run_challenge.py run            # the challenge set
    uv run python scripts/run_challenge.py table          # Tables 9 and 10 from the saved results

``check-frozen`` rebuilds or loads every system and checks that it reproduces its
recorded validation results, writing ``results/part8-frozen-check.json``. ``run`` repeats
that check (the BiLSTM and the labeller are retrained, so the check proves they are the
same models), then merges and validates the shards, translates the questions with the
Part 7 settings, runs every system and writes ``results/part8-challenge.json`` and
``report/tables/challenge.tex``.

The two XLM-R checkpoints are read from ``checkpoints/`` (gitignored), where the seed-0
folders saved on Colab in Parts 6 and 7 are copied from Drive. The BiLSTM is retrained
on the CPU, as recorded in Part 5. Nothing here chooses a threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_integrated_qa as core_qa  # noqa: E402
from nlpproj.abstention import apply_gate, apply_per_language  # noqa: E402
from nlpproj.baselines import RuleBasedAnswerability  # noqa: E402
from nlpproj.bio import span_to_char, to_bio  # noqa: E402
from nlpproj.challenge import (  # noqa: E402
    load_shards,
    merge_shards,
    shared_word_runs,
    write_challenge,
)
from nlpproj.challenge_eval import (  # noqa: E402
    CAUSES,
    PairResult,
    SystemOutput,
    score_pairs,
    sign_test,
    summarise,
)
from nlpproj.data import LANGS, SPLITS, load_frames  # noqa: E402
from nlpproj.evaluation import (  # noqa: E402
    answerability_report,
    span_report,
    squad_example_scores,
)
from nlpproj.integrated_qa import load_checkpoint, predict_outputs  # noqa: E402
from nlpproj.repro import environment_info, pick_device  # noqa: E402
from validate_challenge import validate_records  # noqa: E402

ROOT = core_qa.ROOT
RESULTS = ROOT / "results"
TABLE = ROOT / "report" / "tables" / "challenge.tex"
LANGUAGE_TABLE = ROOT / "report" / "tables" / "challenge-languages.tex"
SHARDS = ROOT / "data" / "challenge"
CHALLENGE = ROOT / "challenge.json"
FROZEN_CHECK = RESULTS / "part8-frozen-check.json"
RESULTS_JSON = RESULTS / "part8-challenge.json"
PART7_JSON = RESULTS / "part7-extensions.json"
TRANSLATIONS = RESULTS / "part7-translations.json"
CHECKPOINTS = ROOT / "checkpoints"
CORE_CHECKPOINT = CHECKPOINTS / "checkpoint-seed0"
TRANSLATE_CHECKPOINT = CHECKPOINTS / "checkpoint-part7-translate-seed0"

SEED = 0
CHALLENGE_LANGS = ("te", "ar")
MIN_CONTEXT_WORDS, MAX_CONTEXT_WORDS = 60, 250
SHARED_RUN = 12  # words in a row shared with a TyDi passage that count as a copy
# Freeze-check tolerances (docs/part8-predictions.md)
SAVED_DECIMALS = 4  # Part 5 saved its probabilities rounded to 4 decimals
MIN_AGREEMENT = 0.99
F1_TOLERANCE = 0.005

RULE, BILSTM, LABELLER = "rule", "bilstm", "labeller"
XLMR, TRANSLATE, PER_LANGUAGE, GATE = "xlmr", "translate", "per_language", "gate"
SYSTEMS = {  # key: (table label, Part)
    RULE: ("Rule", 2),
    BILSTM: ("BiLSTM", 5),
    LABELLER: ("Labeller", 3),
    XLMR: ("XLM-R", 6),
    TRANSLATE: ("Transl.", 7),
    PER_LANGUAGE: (r"Lang.~$\tau$", 7),
    GATE: ("+ Gate", 7),
}


def records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records"))


def dump(value: object, path: Path) -> None:
    """Write JSON, converting NumPy scalars (``bool_``, ``float64``, ...) to Python ones."""

    def plain(o):
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(f"{type(o).__name__} is not JSON serializable")

    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=plain) + "\n", "utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------
# contexts
# --------------------------------------------------------------------------------------


def check_contexts(frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Each shard context's length and the TyDi passages it shares a word run with."""
    corpus = sorted({c for frame in frames.values() for c in frame["context"]})
    rows = []
    for path, shard in load_shards(SHARDS).items():
        for context in dict.fromkeys(r["context"] for r in shard if isinstance(r, dict)):
            pair = next(r["pair_id"] for r in shard if r.get("context") == context)
            rows.append(
                {
                    "shard": path.name,
                    "pair_id": pair,
                    "words": len(context.split()),
                    "shared_with_tydi": len(shared_word_runs(context, corpus, SHARED_RUN)),
                }
            )
    bad = [
        r
        for r in rows
        if r["shared_with_tydi"] or not MIN_CONTEXT_WORDS <= r["words"] <= MAX_CONTEXT_WORDS
    ]
    return {"n_tydi_passages": len(corpus), "contexts": rows, "passed": not bad}


# --------------------------------------------------------------------------------------
# frozen systems
# --------------------------------------------------------------------------------------


def build_bilstm(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[dict, dict]:
    """The Part 5 BiLSTM, seed 0, retrained on the CPU, and its reproduction check."""
    from nlpproj.recurrent import RecurrentConfig, encode, load_embeddings
    from nlpproj.recurrent import load_tokenizer as bilstm_tokenizer
    from nlpproj.recurrent import train as train_bilstm

    part5 = json.loads(core_qa.PART5_JSON.read_text("utf-8"))
    config = RecurrentConfig(**part5["recurrent"]["full"]["config"])
    tokenizer = bilstm_tokenizer()
    data = {
        name: encode(tokenizer, frame["question"], frame["context"], config)
        for name, frame in (("train", train), ("validation", validation))
    }
    run = train_bilstm(
        load_embeddings(),
        config,
        data["train"],
        train["answerable"].astype(bool).to_numpy(),
        data["validation"],
        validation["answerable"].astype(bool).to_numpy(),
        seed=SEED,
        device="cpu",
        pad_id=tokenizer.pad_token_id,
        log=lambda _: None,
    )
    saved = np.asarray(part5["validation_probabilities"][f"recurrent_seed{SEED}"])
    difference = float(np.max(np.abs(run.validation_prob - saved)))
    rounded_equal = bool(np.array_equal(np.round(run.validation_prob, SAVED_DECIMALS), saved))
    recorded_epoch = part5["recurrent"]["full"]["per_seed"][SEED]["best_epoch"]
    check = {
        "max_abs_probability_difference": difference,
        "equal_at_saved_precision": rounded_equal,
        "best_epoch": run.best_epoch,
        "recorded_best_epoch": recorded_epoch,
        "train_seconds": round(run.train_seconds, 1),
        "passed": rounded_equal and run.best_epoch == recorded_epoch,
    }
    system = {"model": run.model, "tokenizer": tokenizer, "config": config}
    return system, {**check, "validation_prob": run.validation_prob}


def bilstm_probabilities(system: dict, questions: list[str], contexts: list[str]) -> np.ndarray:
    from nlpproj.recurrent import encode, predict_prob

    data = encode(system["tokenizer"], questions, contexts, system["config"])
    return predict_prob(system["model"], data, "cpu")


def build_labeller(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[object, dict]:
    """The Part 3 labeller, seed 0, retrained with its recorded settings, and its check."""
    from nlpproj.span_labeller import QuestionConditionedLabeller

    part3 = json.loads(core_qa.PART3_JSON.read_text("utf-8"))
    labeller = QuestionConditionedLabeller.from_results(part3, "question_conditioned", seed=SEED)
    examples = [
        to_bio(r.context, bool(r.answerable), int(r.answer_start), r.answer)
        for r in train.itertuples()
    ]
    labeller.fit(train["question"].tolist(), train["lang"].tolist(), examples)
    gold = [
        to_bio(r.context, bool(r.answerable), int(r.answer_start), r.answer).span
        for r in validation.itertuples()
    ]
    decisions = labeller_decisions(
        labeller, validation["question"], validation["lang"], validation["context"]
    )
    em = float(
        span_report(gold, [d.span for d in decisions], validation["lang"].tolist()).iloc[-1]["em"]
    )
    recorded = part3["models"]["question_conditioned"]["per_seed"][str(SEED)]["validation"][-1][
        "em"
    ]
    return labeller, {
        "em": em,
        "recorded_em": recorded,
        "passed": bool(np.isclose(em, recorded)),
        "train_seconds": round(labeller.train_seconds, 1),
        "abstains": [d.span is None for d in decisions],
    }


def labeller_decisions(labeller, questions, langs, contexts):
    tokens = [to_bio(c, False, -1, "").tokens for c in contexts]
    return labeller.decode(list(questions), list(langs), tokens)


def labeller_outputs(labeller, questions, langs, contexts) -> list[SystemOutput]:
    outputs = []
    for decision, context in zip(
        labeller_decisions(labeller, questions, langs, contexts), contexts, strict=True
    ):
        offsets = to_bio(context, False, -1, "").offsets
        found = span_to_char(context, offsets, decision.span)
        outputs.append(SystemOutput(found is not None, found[1] if found else "", -decision.gain))
    return outputs


def check_xlmr(
    name: str, checkpoint: Path, validation: pd.DataFrame, questions: list[str], device: str
) -> tuple[dict, dict]:
    """A Colab checkpoint run locally on validation, against its saved Colab outputs."""
    if not checkpoint.exists():
        raise SystemExit(f"missing {checkpoint.relative_to(ROOT)}: copy it from Drive first")
    model, tokenizer, config, frozen = load_checkpoint(checkpoint)
    contexts = validation["context"].tolist()
    gold = core_qa.gold_answers(validation)
    if name == XLMR:
        runs = core_qa.load_runs(validation)
    else:
        runs = core_qa.load_runs(validation, RESULTS / "part7-colab", core_qa.TRANSLATE_PREFIX)
    saved = core_qa.run_selection(runs[SEED], gold, contexts)["selected"]
    t0 = perf_counter()
    outputs = predict_outputs(model, tokenizer, config, questions, contexts, device=device)
    seconds = perf_counter() - t0
    d = np.array([o.no_answer_score for o in outputs])
    spans = [o.best_text(c) for o, c in zip(outputs, contexts, strict=True)]
    tau = float(frozen["tau"])
    local = [("" if x > tau else s) for x, s in zip(d, spans, strict=True)]
    colab = [("" if x > tau else s) for x, s in zip(saved["d"], saved["spans"], strict=True)]
    agreement = float(np.mean([a == b for a, b in zip(local, colab, strict=True)]))
    f1 = float(squad_example_scores(gold, local)[1].mean())
    recorded_f1 = float(squad_example_scores(gold, colab)[1].mean())
    check = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint / "model.safetensors"),
        "seed": frozen["seed"],
        "epoch": frozen["epoch"],
        "recorded_epoch": runs[SEED]["selected_epoch"],
        "tau": tau,
        "recorded_tau": float(saved["tau"]),
        "questions": "original" if name == XLMR else frozen["questions"]["file"],
        "decision_agreement": agreement,
        "f1": f1,
        "recorded_f1": recorded_f1,
        "max_abs_d_difference": float(np.max(np.abs(d - saved["d"]))),
        "predict_seconds": round(seconds, 1),
        "device": device,
    }
    check["passed"] = bool(
        agreement >= MIN_AGREEMENT
        and abs(f1 - recorded_f1) <= F1_TOLERANCE
        and check["epoch"] == check["recorded_epoch"]
        and np.isclose(tau, check["recorded_tau"], atol=1e-4)
    )
    system = {"model": model, "tokenizer": tokenizer, "config": config, "tau": tau}
    return system, {
        **check,
        "d": d,
        "spans": spans,
        "saved_d": saved["d"],
        "saved_spans": saved["spans"],
    }


def build_systems(device: str) -> tuple[dict, dict, dict]:
    """Every frozen system, its validation check, and the validation frame."""
    from nlpproj.translation import translated_questions

    frames = load_frames(SPLITS, LANGS)
    train, validation = frames["train"], frames["validation"]
    questions, contexts = validation["question"].tolist(), validation["context"].tolist()
    langs = validation["lang"].tolist()
    answerable = validation["answerable"].astype(bool).to_numpy()
    gold = core_qa.gold_answers(validation)
    part6 = json.loads(core_qa.RESULTS_JSON.read_text("utf-8"))
    frozen_b = json.loads(PART7_JSON.read_text("utf-8"))["per_seed"][str(SEED)]["frozen"]
    checks: dict[str, dict] = {}
    validation_answered: dict[str, np.ndarray] = {}

    t0 = perf_counter()
    rule = RuleBasedAnswerability(lexical_cues=False)
    rule_answered = np.asarray(rule.predict(questions, contexts, langs), dtype=bool)
    macro = answerability_report(answerable, rule_answered, langs).iloc[-1]["macro_f1"]
    recorded = part6["answerability_reports"]["rule"][-1]["macro_f1"]
    checks[RULE] = {"macro_f1": float(macro), "recorded_macro_f1": recorded}
    checks[RULE]["passed"] = bool(np.isclose(macro, recorded))
    validation_answered[RULE] = rule_answered
    print(f"Rule: macro-F1 {macro:.4f} (recorded {recorded:.4f})")

    print("Retraining the BiLSTM (seed 0, CPU) ...")
    bilstm, check = build_bilstm(train, validation)
    p_val = check.pop("validation_prob")
    checks[BILSTM] = check
    validation_answered[BILSTM] = p_val < 0.5
    print(
        f"BiLSTM: max |p - saved| {check['max_abs_probability_difference']:.2e}, "
        f"equal at {SAVED_DECIMALS} decimals: {check['equal_at_saved_precision']}"
    )

    print("Retraining the labeller (seed 0) ...")
    labeller, check = build_labeller(train, validation)
    validation_answered[LABELLER] = ~np.asarray(check.pop("abstains"))
    checks[LABELLER] = check
    print(f"Labeller: EM {check['em']:.4f} (recorded {check['recorded_em']:.4f})")

    translations = json.loads(TRANSLATIONS.read_text("utf-8"))["translations"]
    xlmr_systems, xlmr_d, xlmr_spans = {}, {}, {}
    for name, checkpoint, inputs in (
        (XLMR, CORE_CHECKPOINT, questions),
        (TRANSLATE, TRANSLATE_CHECKPOINT, translated_questions(questions, translations)),
    ):
        print(f"Running {checkpoint.name} on validation ({device}) ...")
        system, check = check_xlmr(name, checkpoint, validation, inputs, device)
        xlmr_d[name], xlmr_spans[name] = check.pop("d"), check.pop("spans")
        saved_d, saved_spans = check.pop("saved_d"), check.pop("saved_spans")
        if name == XLMR:
            core_saved = (saved_d, saved_spans)
        xlmr_systems[name] = system
        checks[name] = check
        validation_answered[name] = xlmr_d[name] <= system["tau"]
        print(
            f"  agreement {check['decision_agreement']:.4f}, F1 {check['f1']:.4f} "
            f"(Colab {check['recorded_f1']:.4f})"
        )

    taus = frozen_b["per_language_taus"]
    tau_g, theta = frozen_b["gate"]["tau"], frozen_b["gate"]["theta"]
    saved_p = np.asarray(
        json.loads(core_qa.PART5_JSON.read_text("utf-8"))["validation_probabilities"][
            f"recurrent_seed{SEED}"
        ]
    )
    for name, decide in (
        (PER_LANGUAGE, lambda d, s, p: apply_per_language(d, s, langs, taus)),
        (GATE, lambda d, s, p: apply_gate(d, p, s, tau_g, theta)),
    ):
        local = decide(xlmr_d[XLMR], xlmr_spans[XLMR], p_val)
        reference = decide(*core_saved, saved_p)
        f1 = float(squad_example_scores(gold, local)[1].mean())
        recorded_f1 = float(squad_example_scores(gold, reference)[1].mean())
        checks[name] = {"f1": f1, "recorded_f1": recorded_f1}
        checks[name]["passed"] = bool(abs(f1 - recorded_f1) <= F1_TOLERANCE)
        validation_answered[name] = np.array([p != "" for p in local])
    checks[PER_LANGUAGE]["taus"] = taus
    checks[GATE].update({"tau": tau_g, "theta": theta})

    reference_rates = {
        name: records(answerability_report(answerable, validation_answered[name], langs))
        for name in SYSTEMS
    }
    systems = {
        RULE: rule,
        BILSTM: bilstm,
        LABELLER: labeller,
        **xlmr_systems,
        "frozen_b": {"taus": taus, "tau": tau_g, "theta": theta},
    }
    summary = {
        "checks": checks,
        "passed": bool(all(c["passed"] for c in checks.values())),
        "validation_answerability": reference_rates,
        "build_seconds": round(perf_counter() - t0),
    }
    return systems, summary, frames


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------


def load_challenge() -> list[dict]:
    merged = merge_shards(load_shards(SHARDS))
    errors = validate_records(merged)
    if errors:
        raise SystemExit("the challenge set is invalid:\n- " + "\n- ".join(errors))
    if {r["lang"] for r in merged} - set(CHALLENGE_LANGS):
        raise SystemExit(f"languages other than {CHALLENGE_LANGS} in the shards")
    write_challenge(merged, CHALLENGE)
    return merged


def translate_challenge(challenge: list[dict], device: str) -> list[str]:
    """The challenge questions in English, with Part 7's NLLB settings."""
    from nlpproj.translation import (
        TranslationConfig,
        distinct_questions,
        load_translator,
        translate,
    )

    recorded = json.loads(TRANSLATIONS.read_text("utf-8"))["config"]
    config = TranslationConfig(**recorded)
    tokenizer, model = load_translator(config, device)
    questions = [r["question"] for r in challenge]
    english = {}
    for lang, group in distinct_questions(questions, [r["lang"] for r in challenge]).items():
        english.update(
            zip(group, translate(group, lang, tokenizer, model, config, device), strict=True)
        )
    return [english[q] for q in questions]


def system_outputs(systems: dict, challenge: list[dict], english: list[str], device: str):
    questions = [r["question"] for r in challenge]
    contexts = [r["context"] for r in challenge]
    langs = [r["lang"] for r in challenge]
    p = bilstm_probabilities(systems[BILSTM], questions, contexts)
    outputs = {
        RULE: [SystemOutput(bool(a)) for a in systems[RULE].predict(questions, contexts, langs)],
        BILSTM: [SystemOutput(bool(x < 0.5), score=float(x)) for x in p],
        LABELLER: labeller_outputs(systems[LABELLER], questions, langs, contexts),
    }
    d = {}
    for name, inputs in ((XLMR, questions), (TRANSLATE, english)):
        system = systems[name]
        decoded = predict_outputs(
            system["model"], system["tokenizer"], system["config"], inputs, contexts, device=device
        )
        d[name] = np.array([o.no_answer_score for o in decoded])
        spans = [o.best_text(c) for o, c in zip(decoded, contexts, strict=True)]
        outputs[name] = [
            SystemOutput(bool(x <= system["tau"]), s, float(x))
            for x, s in zip(d[name], spans, strict=True)
        ]
    core_spans = [o.span for o in outputs[XLMR]]
    frozen_b = systems["frozen_b"]
    for name, predictions in (
        (PER_LANGUAGE, apply_per_language(d[XLMR], core_spans, langs, frozen_b["taus"])),
        (GATE, apply_gate(d[XLMR], p, core_spans, frozen_b["tau"], frozen_b["theta"])),
    ):
        outputs[name] = [
            SystemOutput(pred != "", span, float(x) if name == PER_LANGUAGE else None)
            for pred, span, x in zip(predictions, core_spans, d[XLMR], strict=True)
        ]
    return outputs


def prediction_outcomes(summary: dict, tests: dict) -> dict[str, dict[str, object]]:
    """The five predictions of docs/part8-predictions.md, checked mechanically."""

    def row(system, lang):
        return next(r for r in summary[system] if r["lang"] == lang)

    xlmr_ar_u = row(XLMR, "ar")["unanswerable_correct"]
    rule_pairs, bilstm_pairs = (
        row(RULE, "all")["pairs_correct"],
        row(BILSTM, "all")["pairs_correct"],
    )
    direction = row(XLMR, "all")["direction"]
    gate_pairs, core_pairs = row(GATE, "all")["pairs_correct"], row(XLMR, "all")["pairs_correct"]
    te_core, te_translate = row(XLMR, "te"), row(TRANSLATE, "te")
    return {
        "1 XLM-R abstains on at most 7 of 10 Arabic twins": {
            "observed": xlmr_ar_u,
            "held": xlmr_ar_u <= 7,
        },
        "2 rule 0 pairs, BiLSTM at most 3": {
            "observed": {"rule": rule_pairs, "bilstm": bilstm_pairs},
            "held": rule_pairs == 0 and bilstm_pairs <= 3,
        },
        "3 XLM-R direction in at least 15 of 20 pairs": {
            "observed": direction,
            "p_value": tests["direction"][XLMR]["p_value"],
            "held": direction is not None and direction >= 15,
        },
        "4 gate more pairs than XLM-R": {
            "observed": {"gate": gate_pairs, "xlmr": core_pairs},
            "held": gate_pairs > core_pairs,
        },
        "5 translate: Telugu exact answers not fewer, Telugu pairs more": {
            "observed": {
                "answerable_correct": [
                    te_core["answerable_correct"],
                    te_translate["answerable_correct"],
                ],
                "pairs_correct": [te_core["pairs_correct"], te_translate["pairs_correct"]],
            },
            "held": te_translate["answerable_correct"] >= te_core["answerable_correct"]
            and te_translate["pairs_correct"] > te_core["pairs_correct"],
        },
    }


def write_table(summary: dict) -> None:
    """Table 9 over both languages, and its split by language for the appendix.

    Following the course announcement of 26 October 2026, each system is scored once on
    the answerable and once on the unanswerable records: the share of answerable
    records it answers (answerable-class recall), with SQuAD-v2 EM and F1 for systems
    that return spans, and the share of unanswerable records it abstains on.
    """

    def count(value) -> str:
        return "--" if value is None else str(value)

    def mean(value) -> str:
        if value is None:
            return "--"
        return "1.0" if value >= 1 else f"{value:.2f}".lstrip("0")

    def rate(value, n) -> str:
        return mean(None if value is None else value / n)

    def metrics(row: dict, spans: bool) -> list[str]:
        n = row["n"]
        return [
            rate(row["answered"], n),
            rate(row["answerable_correct"], n) if spans else "--",
            mean(row["answerable_f1"]),
            rate(row["unanswerable_correct"], n),
        ]

    def has_spans(name: str) -> bool:
        return summary[name][-1]["answerable_f1"] is not None

    lines = [
        "% GENERATED by scripts/run_challenge.py -- edit the script, not this file.",
        "",
        r"\begin{tabular}{lrrr@{\hskip 5pt}r@{\hskip 5pt}r@{\hskip 5pt}rrr@{\hskip 5pt}r}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Answerable} & Unans. & & \multicolumn{3}{c}{Failure} & \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-5} \cmidrule(lr){7-9}",
        r"System & Ans. & EM & F1 & Abst. & Pairs & Abs. & Ext. & Alt. & Dir. \\",
        r"\midrule",
    ]
    for name, (label, _) in SYSTEMS.items():
        overall = summary[name][-1]
        values = [
            *metrics(overall, has_spans(name)),
            count(overall["pairs_correct"]),
            *(count(overall[c]) for c in CAUSES),
            count(overall["direction"]),
        ]
        if name == XLMR:
            lines.append(r"\midrule")
        lines.append(f"{label} & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    TABLE.write_text("\n".join(lines), encoding="utf-8")

    names = {"te": "Telugu", "ar": "Arabic"}
    lines = [
        "% GENERATED by scripts/run_challenge.py -- edit the script, not this file.",
        "",
        r"\begin{tabular}{l" + "@{\\hskip 8pt}rrrrr" * len(CHALLENGE_LANGS) + "}",
        r"\toprule",
        " & "
        + " & ".join(
            rf"\multicolumn{{5}}{{c}}{{{names.get(lang, lang)} (5 pairs)}}"
            for lang in CHALLENGE_LANGS
        )
        + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 5 * k}-{6 + 5 * k}}}" for k in range(len(CHALLENGE_LANGS))),
        "System" + r" & Ans. & EM & F1 & Abst. & Pairs" * len(CHALLENGE_LANGS) + r" \\",
        r"\midrule",
    ]
    for name, (label, _) in SYSTEMS.items():
        rows = {r["lang"]: r for r in summary[name]}
        values = []
        for lang in CHALLENGE_LANGS:
            values += [*metrics(rows[lang], has_spans(name)), count(rows[lang]["pairs_correct"])]
        if name == XLMR:
            lines.append(r"\midrule")
        lines.append(f"{label} & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    LANGUAGE_TABLE.write_text("\n".join(lines), encoding="utf-8")


def resummarise() -> dict:
    """Recompute the summary from the saved per-pair results and store it."""
    result = json.loads(RESULTS_JSON.read_text("utf-8"))
    summary = {}
    for name in SYSTEMS:
        pairs = [
            PairResult(**{k: v for k, v in p.items() if k != "correct"})
            for p in result["pairs"][name]
        ]
        summary[name] = summarise(pairs, CHALLENGE_LANGS)
    result["summary"] = summary
    dump(result, RESULTS_JSON)
    return summary


def run(device: str) -> None:
    started = perf_counter()
    challenge = load_challenge()
    print(f"Challenge set: {len(challenge)} valid records")
    systems, frozen, frames = build_systems(device)
    if not frozen["passed"]:
        raise SystemExit("the frozen-system check failed; see check-frozen")
    contexts = check_contexts(frames)
    print("Translating the challenge questions (Part 7 NLLB settings) ...")
    english = translate_challenge(challenge, device)
    outputs = system_outputs(systems, challenge, english, device)

    pairs = {name: score_pairs(challenge, outputs[name]) for name in SYSTEMS}
    summary = {name: summarise(pairs[name], CHALLENGE_LANGS) for name in SYSTEMS}
    tests = {"direction": {}, "mcnemar_pairs": {}}
    for name in SYSTEMS:
        overall = summary[name][-1]
        if overall["direction"] is not None:
            tests["direction"][name] = {
                "successes": overall["direction"],
                "n": overall["n"],
                "p_value": sign_test(overall["direction"], overall["n"]),
            }
    correct = {name: np.array([p.correct for p in pairs[name]]) for name in SYSTEMS}
    for other in (TRANSLATE, PER_LANGUAGE, GATE):
        tests["mcnemar_pairs"][f"{XLMR} vs {other}"] = core_qa.mcnemar(
            correct[XLMR], correct[other]
        )

    result = {
        "part": 8,
        "predictions": "docs/part8-predictions.md",
        "challenge_sha256": sha256(CHALLENGE),
        "n_records": len(challenge),
        "seed": SEED,
        "systems": {
            name: {"label": label, "part": part} for name, (label, part) in SYSTEMS.items()
        },
        "frozen_check": frozen,
        "contexts": contexts,
        "records": [
            {
                "id": r["id"],
                "pair_id": r["pair_id"],
                "created_by": r["created_by"],
                "lang": r["lang"],
                "alteration": r.get("alteration"),
                "answerable": r["answerable"],
                "question": r["question"],
                "translation": t,
                "answer": r["answer"],
                "outputs": {name: asdict(outputs[name][k]) for name in SYSTEMS},
            }
            for k, (r, t) in enumerate(zip(challenge, english, strict=True))
        ],
        "pairs": {name: [p.to_json() for p in pairs[name]] for name in SYSTEMS},
        "summary": summary,
        "tests": tests,
        "prediction_outcomes": prediction_outcomes(summary, tests),
        "total_seconds": round(perf_counter() - started),
        "environment": environment_info(),
    }
    dump(result, RESULTS_JSON)
    write_table(summary)
    print(f"Wrote {RESULTS_JSON.relative_to(ROOT)} and {TABLE.relative_to(ROOT)}")
    for name, rows in summary.items():
        overall = rows[-1]
        print(
            f"  {name:13s} A {overall['answerable_correct']:2d} U "
            f"{overall['unanswerable_correct']:2d} pairs {overall['pairs_correct']:2d}"
        )
    for claim, outcome in result["prediction_outcomes"].items():
        print(f"  {'held' if outcome['held'] else 'REFUTED':8s} {claim}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("contexts", "check-frozen", "run", "table"))
    parser.add_argument(
        "--device", default=None, help="for XLM-R and NLLB (default: mps, cuda, cpu)"
    )
    args = parser.parse_args(argv)
    device = args.device or pick_device()
    if args.command == "table":
        write_table(resummarise())
        print(f"Wrote {TABLE.relative_to(ROOT)} and {LANGUAGE_TABLE.relative_to(ROOT)}")
        return
    if args.command == "contexts":
        report = check_contexts(load_frames(SPLITS, LANGS))
        for row in report["contexts"]:
            print(row)
        print("passed" if report["passed"] else "FAILED")
        raise SystemExit(0 if report["passed"] else 1)
    if args.command == "check-frozen":
        if any(load_shards(SHARDS).values()):
            print("note: the shards are no longer empty")
        _, frozen, _ = build_systems(device)
        frozen["environment"] = environment_info()
        dump(frozen, FROZEN_CHECK)
        for name, check in frozen["checks"].items():
            print(f"  {'passed' if check['passed'] else 'FAILED':7s} {name}")
        print(f"Wrote {FROZEN_CHECK.relative_to(ROOT)}")
        raise SystemExit(0 if frozen["passed"] else 1)
    run(device)


if __name__ == "__main__":
    main()
