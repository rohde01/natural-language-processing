"""Answerability baselines: majority class and the deterministic rule."""

from __future__ import annotations

import pytest

from nlpproj.baselines import (
    MajorityClassAnswerability,
    RuleBasedAnswerability,
    is_polar_question,
)

CONTEXT_WITH_NUMBERS = "Paris became the capital of France in 987 and has 2.1 million people."
CONTEXT_NO_NUMBERS = "Paris is the capital of France and lies on the Seine."


def test_majority_class_fits_and_predicts() -> None:
    model = MajorityClassAnswerability().fit([True, True, False])
    assert model.majority is True
    assert model.predict(4) == [True, True, True, True]
    assert MajorityClassAnswerability().fit([False, False, True]).predict(2) == [False, False]


def test_majority_class_requires_fit_and_labels() -> None:
    with pytest.raises(RuntimeError):
        MajorityClassAnswerability().predict(1)
    with pytest.raises(ValueError):
        MajorityClassAnswerability().fit([])


@pytest.mark.parametrize(
    ("question", "lang", "expected"),
    [
        ("هل الإسلام ديانة عداءية؟", "ar", True),
        ("ما هي عاصمة فرنسا؟", "ar", False),
        ("متى تأسست باريس؟", "ar", False),
        ("달은 자체발광하는가?", "ko", True),
        ("이스트는 균계에 속하나요?", "ko", True),
        ("DNA를 바꿀 수 있을까?", "ko", True),  # -ㄹ까 ending; a training question
        ("30년 전쟁의 승자는 누구인가?", "ko", False),
        ("팔레스타인 수도는 어딘가요?", "ko", False),  # contracted 어디인가요
        ("중국에서 가장 긴 해변은?", "ko", False),  # elliptical wh-question, topic marker
        ("భారతదేశం ఒక ప్రజాస్వామ్య దేశమా?", "te", True),
        ("ఒరెగాన్ రాష్ట్రంలోని అతిపెద్ద నగరం ఏది ?", "te", False),
        ("విశాఖపట్నం ఆంధ్రప్రదేశ్ లో ఎన్నో అతిపెద్ద జిల్లా?", "te", False),
        ("Is Paris the capital of France?", "en", False),  # unsupported language
        ("", "ko", False),
        ("?", "ar", False),
    ],
)
def test_polar_question_detection(question: str, lang: str, expected: bool) -> None:
    assert is_polar_question(question, lang) is expected


def test_rule_without_lexical_cues_is_polar_only() -> None:
    rule = RuleBasedAnswerability()
    decision = rule.decide("هل الإسلام ديانة عداءية؟", CONTEXT_NO_NUMBERS, "ar")
    assert decision.answerable is False
    assert decision.reason == "polar-question"
    decision = rule.decide("متى تأسست باريس؟", CONTEXT_NO_NUMBERS, "ar")
    assert decision.answerable is True
    assert decision.reason == "default-answerable"


def test_rule_lexical_cues_anchor_mismatch_uses_latin_words_only() -> None:
    rule = RuleBasedAnswerability(lexical_cues=True)
    assert rule.anchors("NASA는 언제 2019년에 설립되었는가? A") == ("nasa",)
    decision = rule.decide("NASA는 언제 설립되었는가?", CONTEXT_WITH_NUMBERS, "ko")
    assert decision.answerable is False
    assert decision.reason == "anchor-mismatch"
    decision = rule.decide("Paris는 언제 설립되었는가?", CONTEXT_WITH_NUMBERS, "ko")
    assert decision.answerable is True


def test_rule_lexical_cues_answer_type() -> None:
    rule = RuleBasedAnswerability(lexical_cues=True)
    when = rule.decide("متى تأسست باريس؟", CONTEXT_NO_NUMBERS, "ar")
    assert (when.answerable, when.reason) == (False, "when-without-number")
    how_many = rule.decide("파리에는 몇 명이 사는가?", CONTEXT_NO_NUMBERS, "ko")
    assert (how_many.answerable, how_many.reason) == (False, "how-many-without-number")
    # A number word in the context satisfies the expected type.
    assert rule.decide("파리에는 몇 명이 사는가?", "Paris has two rivers.", "ko").answerable is True
    assert rule.decide("متى تأسست باريس؟", CONTEXT_WITH_NUMBERS, "ar").answerable is True


def test_predict_is_deterministic_and_checks_lengths() -> None:
    rule = RuleBasedAnswerability()
    questions = ["هل الإسلام ديانة عداءية؟", "ما هي عاصمة فرنسا؟"]
    contexts = [CONTEXT_NO_NUMBERS] * 2
    langs = ["ar", "ar"]
    assert rule.predict(questions, contexts, langs) == [False, True]
    assert rule.predict(questions, contexts, langs) == rule.predict(questions, contexts, langs)
    with pytest.raises(ValueError):
        rule.predict(questions, contexts, ["ar"])
