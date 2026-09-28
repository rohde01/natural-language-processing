"""The Part 5 logistic-regression features and a toy fit."""

from __future__ import annotations

import numpy as np

from nlpproj.answerability import (
    ContextSummary,
    LogisticAnswerability,
    anchors,
    pair_features,
    question_features,
)
from nlpproj.data import seen_questions

POLAR_KO = "지구는 둥근가요?"  # "is the earth round?"
WHEN_KO = "NASA는 언제 설립되었나?"  # "when was NASA founded?"
CONTEXT = "NASA was founded in 1958 by the United States."


def test_question_features_bag_first_last_suffixes_and_length() -> None:
    features = question_features(POLAR_KO, "ko")
    assert features["lang=ko"] == 1.0
    assert {"q=지구는", "q=둥근가요", "q=?"} <= features.keys()
    assert {"first=지구는", "last=둥근가요"} <= features.keys()  # punctuation is skipped
    assert {"suf1=요", "suf2=가요", "suf3=근가요"} <= features.keys()
    assert "qlen=5" in features  # two content tokens


def test_question_tokens_drop_format_characters_and_fold_latin_case() -> None:
    zwnj = "‌"
    features = question_features(f"NASA ఎప్పుడు{zwnj}?", "te")
    assert "q=nasa" in features and "q=ఎప్పుడు" in features
    assert not any(zwnj in name for name in features)


def test_anchors_are_latin_words_and_digit_strings() -> None:
    assert anchors("NASA는 1958년 X 언제?") == {"nasa", "1958"}


def test_context_summary_finds_years_numbers_and_words() -> None:
    summary = ContextSummary.of(CONTEXT)
    assert summary.has_year and summary.has_number
    assert "nasa" in summary.words
    words_only = ContextSummary.of("It has seven stages.")
    assert not words_only.has_year and words_only.has_number
    assert not ContextSummary.of("No numbers here.").has_number


def test_interaction_features_depend_on_the_context() -> None:
    with_year = pair_features(WHEN_KO, ContextSummary.of(CONTEXT), "ko")
    without = pair_features(WHEN_KO, ContextSummary.of("The agency is in Washington."), "ko")
    assert with_year["anchors=all"] == 1.0 and without["anchors=none"] == 1.0
    assert "q=언제&cyear=1" in with_year and "q=언제&cyear=0" in without
    assert "cyear=1" in with_year and "cyear=0" in without


def test_question_only_ablation_has_no_context_features() -> None:
    features = pair_features(WHEN_KO, ContextSummary.of(CONTEXT), "ko", use_context=False)
    assert features == question_features(WHEN_KO, "ko")


def test_toy_fit_learns_the_polar_particle() -> None:
    questions = ["هل الأرض كروية؟", "هل الشمس نجم؟", "متى تأسست باريس؟", "من أسس باريس؟"] * 5
    contexts = [ContextSummary.of("Paris was founded in 250 BC.")] * len(questions)
    langs = ["ar"] * len(questions)
    answerable = [False, False, True, True] * 5
    model = LogisticAnswerability(C=10.0).fit(questions, contexts, langs, answerable)
    new = ["هل القمر كوكب؟", "متى ولد نابليون؟"]  # "is the moon a planet?", "when ... born?"
    assert model.predict(new, contexts[:2], ["ar", "ar"]) == [False, True]
    assert model.weights()["q=هل"] > 0  # positive weights are evidence for unanswerable
    top = model.top_features(3)
    assert top["unanswerable"][0][1] >= top["unanswerable"][-1][1]
    assert model.n_train_examples == 20 and model.n_features > 0


def test_seen_questions_is_a_verbatim_lookup() -> None:
    mask = seen_questions(["a?", "b?", "a ?"], ["a?", "c?"])
    assert mask.dtype == bool
    assert mask.tolist() == [True, False, False]
    assert seen_questions([], ["a"]).shape == (0,)
    assert np.array_equal(seen_questions(["x"], iter(["x"])), [True])
