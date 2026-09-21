"""The question-conditioned labeller: conditioning, a toy fit, determinism."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from nlpproj.bio import to_bio
from nlpproj.span_labeller import (
    N_FEATURES,
    QuestionConditionedLabeller,
    bucket,
    question_features,
    token_category,
    word_shape,
)
from nlpproj.tokenization import word_tokenize

TOKENS = word_tokenize("Paris ( founded 250 BC ) became the capital in 987 .")
WHEN = "متى تأسست باريس؟"  # "when was Paris founded?"
WHO = "من أسس باريس؟"  # "who founded Paris?"


def test_token_categories_shapes_and_buckets() -> None:
    assert [token_category(t) for t in ["1959", "250", "July", "seven", ",", "Paris", "the"]] == [
        "year",
        "number",
        "month",
        "numword",
        "punct",
        "cap",
        "lower",
    ]
    assert token_category("హైదరాబాదు") == "other"
    assert word_shape("Paris") == "Xxxxx"
    assert word_shape("Constantinople") == "Xxxxx"  # runs capped at four
    assert word_shape("1959") == "dddd"
    assert word_shape("U.S.") == "X.X."
    assert (bucket(0, (0, 1, 5)), bucket(4, (0, 1, 5)), bucket(9, (0, 1, 5))) == ("0", "5", ">5")


def test_question_features_are_language_plus_distinct_casefolded_tokens() -> None:
    assert question_features("NASA는 NASA 언제?", "ko") == ["lang=ko", "q=nasa", "q=는", "q=언제"]


def test_the_question_changes_the_features_of_every_context_token() -> None:
    labeller = QuestionConditionedLabeller()
    when = labeller.token_features(WHEN, "ar", TOKENS)
    who = labeller.token_features(WHO, "ar", TOKENS)
    assert len(when) == len(TOKENS)
    assert all(set(a) != set(b) for a, b in zip(when, who, strict=True))
    # Every token carries every question feature in conjunction with its context parts.
    assert all(any(f.startswith("q=متى&class=") for f in row) for row in when)


def test_context_only_ablation_ignores_the_question() -> None:
    labeller = QuestionConditionedLabeller(use_question=False)
    when = labeller.token_features(WHEN, "ar", TOKENS)
    assert when == labeller.token_features(WHO, "ko", TOKENS)
    assert not any("q=" in f or "lang=" in f for row in when for f in row)


def test_prev_word_conjunctions_are_optional() -> None:
    plain = QuestionConditionedLabeller().token_features(WHEN, "ar", TOKENS)
    lexical = QuestionConditionedLabeller(prev_word_conjunctions=True).token_features(
        WHEN, "ar", TOKENS
    )
    assert "q=متى&prev=in" in lexical[TOKENS.index("987")]
    assert not any("&prev=" in f for row in plain for f in row)


# --------------------------------------------------------------------------------------
# A toy task only a question-conditioned model can solve: the same context, and the
# question decides whether the answer is the year or the city.
# --------------------------------------------------------------------------------------

NAMES = ["Ada", "Omar", "Mina", "Ravi", "Lena", "Karim", "Sara", "Jonas"]
CITIES = ["Paris", "Rome", "New York", "Cairo", "Seoul", "Los Angeles", "Lima", "Oslo"]


def toy_examples(n: int, seed: int) -> tuple[list[str], list[str], list, list[str]]:
    rng = random.Random(seed)
    questions, langs, examples, kinds = [], [], [], []
    for _ in range(n):
        name, city, year = rng.choice(NAMES), rng.choice(CITIES), str(rng.randint(1900, 1999))
        context = f"{name} was born in {year} in {city} and later moved away."
        kind = rng.choice(["when", "where"])
        answer = year if kind == "when" else city
        question = f"متى ولد {name}؟" if kind == "when" else f"أين ولد {name}؟"
        questions.append(question)
        langs.append("ar")
        examples.append(to_bio(context, True, context.index(answer), answer))
        kinds.append(kind)
    return questions, langs, examples, kinds


def fitted(**kwargs) -> QuestionConditionedLabeller:
    questions, langs, examples, _ = toy_examples(120, seed=0)
    return QuestionConditionedLabeller(n_features=2**18, **kwargs).fit(questions, langs, examples)


def test_toy_fit_uses_the_question_to_pick_the_answer_type() -> None:
    labeller = fitted()
    assert labeller.n_train_examples == 120
    questions, langs, examples, _ = toy_examples(40, seed=1)
    decisions = labeller.decode(questions, langs, [e.tokens for e in examples])
    exact = sum(d.best_span == e.span for d, e in zip(decisions, examples, strict=True))
    assert exact >= 36

    weights = labeller.question_weights(["متى", "أين"], top=2)
    assert ("متى", "year") in [(token, cls) for token, cls, _ in weights]


def test_toy_context_only_model_cannot_tell_when_from_where() -> None:
    labeller = fitted(use_question=False)
    context = "Ada was born in 1950 in Rome and later moved away."
    tokens = to_bio(context, False, -1, "").tokens
    when, where = labeller.decode(["متى ولد Ada؟", "أين ولد Ada؟"], ["ar", "ar"], [tokens, tokens])
    assert when.best_span == where.best_span


def test_same_seed_gives_identical_predictions() -> None:
    questions, langs, examples, _ = toy_examples(10, seed=2)
    tokens = [e.tokens for e in examples]
    a = fitted(seed=3)
    b = fitted(seed=3)
    features, lengths = a.featurise(questions, langs, tokens)
    for x, y in zip(
        a.log_probs_from_features(features, lengths),
        b.log_probs_from_features(features, lengths),
        strict=True,
    ):
        assert np.array_equal(x, y)


def test_fit_requires_all_three_labels_and_predict_requires_fit() -> None:
    context = "Ada was born in Rome."
    single_token = [to_bio(context, True, context.index("Rome"), "Rome")] * 3
    with pytest.raises(ValueError, match="O, B and I"):
        QuestionConditionedLabeller(n_features=2**10).fit(["q"] * 3, ["ar"] * 3, single_token)
    with pytest.raises(RuntimeError):
        QuestionConditionedLabeller(n_features=2**10).decode(["q"], ["ar"], [["a"]])


RESULTS = Path(__file__).resolve().parent.parent / "results" / "part3-span-labelling.json"


def test_the_default_hashing_size_is_the_evaluated_one() -> None:
    assert QuestionConditionedLabeller().n_features == N_FEATURES == 2**24


def test_from_results_takes_shared_settings_from_training_and_the_rest_from_config() -> None:
    summary = {
        "training": {"epochs": 15, "n_features": 2**24},
        "models": {
            "question_conditioned": {
                "config": {"use_question": True, "prev_word_conjunctions": True, "alpha": 1e-6}
            }
        },
    }
    labeller = QuestionConditionedLabeller.from_results(summary, seed=2)
    assert (labeller.epochs, labeller.n_features, labeller.alpha, labeller.seed) == (
        15,
        2**24,
        1e-6,
        2,
    )
    assert labeller.use_question and labeller.prev_word_conjunctions
    # A results file that records them in the model's config too: config wins.
    summary["models"]["question_conditioned"]["config"]["epochs"] = 20
    assert QuestionConditionedLabeller.from_results(summary).epochs == 20


def test_the_recorded_results_rebuild_the_evaluated_labellers() -> None:
    summary = json.loads(RESULTS.read_text(encoding="utf-8"))
    for model in ("question_conditioned", "context_only"):
        labeller = QuestionConditionedLabeller.from_results(summary, model)
        assert labeller.n_features == N_FEATURES
        assert labeller.epochs == summary["training"]["epochs"]
    assert QuestionConditionedLabeller.from_results(summary).prev_word_conjunctions
    assert not QuestionConditionedLabeller.from_results(summary, "context_only").use_question
