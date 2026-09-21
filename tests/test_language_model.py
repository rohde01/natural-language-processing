"""Part 4 language models: tokenisation, unknown tokens, Kneser-Ney, perplexity, CV."""

from __future__ import annotations

import math

import pytest

from nlpproj.language_model import (
    BOS,
    EOS,
    UNK,
    KneserNeyLM,
    UniformLM,
    UnigramLM,
    Vocabulary,
    cross_validate,
    distinct,
    fold_indices,
    language_model_table_latex,
    lm_tokenize,
    perplexity,
    select_order,
)
from nlpproj.tokenization import word_tokenize

# Three toy questions, vocabulary {a, b, c}. The bigram probabilities below are worked
# out by hand in test_bigram_matches_the_hand_computation.
TOY = [["a", "b"], ["a", "c"], ["b", "c"]]


def _toy(order: int, min_count: int = 1) -> KneserNeyLM:
    return KneserNeyLM(order).fit(TOY, Vocabulary.fit(TOY, min_count))


def test_lm_tokenize_deletes_format_characters_and_casefolds_latin() -> None:
    # A zero-width non-joiner inside a Telugu word ("in the film"): the project tokeniser
    # splits the word there and keeps the joiner as a token; the LM tokens do not.
    word = "సినిమా\u200cలో"
    assert len(word_tokenize(word)) == 3
    assert lm_tokenize(f"{word} ఎవరు?") == ["సినిమాలో", "ఎవరు", "?"]
    assert lm_tokenize("متى تأسست NASA؟\u200e") == ["متى", "تأسست", "nasa", "؟"]
    assert lm_tokenize("NASA의 설립 연도는?") == ["nasa", "의", "설립", "연도는", "?"]


def test_distinct_keeps_the_first_occurrence_of_each_question() -> None:
    assert distinct(["q2", "q1", "q2", "q3", "q1"]) == ["q2", "q1", "q3"]


def test_vocabulary_keeps_types_seen_twice_and_maps_the_rest_to_unk() -> None:
    vocabulary = Vocabulary.fit([["x", "y", "x"], ["y", "z"]])
    assert vocabulary.types == {"x", "y"}
    assert vocabulary.map(["x", "z", "w"]) == ["x", UNK, UNK]
    assert vocabulary.predictable == {"x", "y", UNK, EOS}
    assert len(vocabulary) == 4
    assert BOS not in vocabulary.predictable


def test_uniform_perplexity_is_the_vocabulary_size() -> None:
    vocabulary = Vocabulary.fit(TOY, 1)
    model = UniformLM().fit(TOY, vocabulary)
    logprobs = [
        lp for sentence in [["a"], ["c", "b", "q"]] for lp in model.token_logprobs(sentence)
    ]
    assert len(logprobs) == 6  # four tokens and two end markers
    assert perplexity(logprobs) == pytest.approx(len(vocabulary)) == pytest.approx(5)


def test_unigram_is_the_relative_frequency_including_the_end_marker() -> None:
    model = UnigramLM().fit(TOY, Vocabulary.fit(TOY, 1))
    # Nine predicted symbols: a, b, c twice each and </s> three times.
    assert [math.exp(lp) for lp in model.token_logprobs(["a", "zz"])] == pytest.approx(
        [2 / 9, 0.0, 3 / 9]
    )


def test_bigram_matches_the_hand_computation() -> None:
    # |V| = 5 ({a, b, c, <unk>, </s>}). Bigram counts: (<s>,a) 2, (<s>,b) 1, (a,b) 1,
    # (a,c) 1, (b,c) 1, (b,</s>) 1, (c,</s>) 2, so D2 = 5 / (5 + 2*2) = 5/9.
    # Continuation counts: a 1 (only after <s>), b 2, c 2, </s> 2, so D1 = 1 / (1 + 2*3)
    # = 1/7 and p1(w) = (N(.w) - 1/7 + (1/7) * 4 * (1/5)) / 7 = (N(.w) - 1/35) / 7.
    model = _toy(2)
    assert model.discounts[1:] == pytest.approx([1 / 7, 5 / 9])
    p1 = {"a": 34 / 245, "b": 69 / 245, "c": 69 / 245, EOS: 69 / 245, UNK: 4 / 245}
    # A history never seen at order 2 falls back to p1, which prefers b to a although
    # both occur twice: a only ever follows <s>.
    for word, expected in p1.items():
        assert model.prob(word, [UNK]) == pytest.approx(expected)
    # After a: (1 - 5/9 + (5/9) * 2 * p1(b)) / 2 and ((5/9) * 2 * p1(</s>)) / 2.
    assert model.prob("b", ["a"]) == pytest.approx(167 / 441)
    assert model.prob(EOS, ["a"]) == pytest.approx(23 / 147)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "history", [[], [BOS], ["a"], ["b", "c"], [UNK, UNK, UNK], [BOS, "a", "b"], ["c", "c", "a"]]
)
def test_every_distribution_sums_to_one(order: int, history: list[str]) -> None:
    model = _toy(order)
    total = sum(model.prob(word, history) for word in model.vocabulary.predictable)
    assert total == pytest.approx(1.0, abs=1e-12)
    assert all(model.prob(word, history) > 0 for word in model.vocabulary.predictable)


def test_ngrams_starting_with_bos_keep_raw_counts() -> None:
    model = _toy(3)
    # Two questions start with a, one with b. Continuation counts would give 1 each,
    # because only <s> can precede "<s> a".
    assert model._counts[2][(BOS,)] == {"a": 2, "b": 1}
    # Other bigrams count their distinct predecessors: "b c" follows <s> and nothing else.
    assert model._counts[2][("b",)] == {"c": 1, EOS: 1}


def test_unknown_tokens_are_scored_as_unk_at_test_time() -> None:
    model = KneserNeyLM(2).fit(TOY, Vocabulary.fit(TOY, 1))
    assert model.token_logprobs(["a", "never-seen"]) == pytest.approx(
        model.token_logprobs(["a", UNK])
    )


def test_perplexity_is_the_exponentiated_mean_negative_log_probability() -> None:
    assert perplexity([math.log(0.5), math.log(0.125)]) == pytest.approx(4.0)
    assert perplexity([math.log(0.5), -math.inf]) == math.inf
    with pytest.raises(ValueError):
        perplexity([])


def test_folds_partition_the_items_and_depend_only_on_the_seed() -> None:
    folds = fold_indices(23, 5, seed=0)
    assert sorted(i for fold in folds for i in fold) == list(range(23))
    assert [len(fold) for fold in folds] == [5, 5, 5, 4, 4]
    assert fold_indices(23, 5, seed=0) == folds
    assert fold_indices(23, 5, seed=1) != folds


def test_cross_validation_and_order_selection() -> None:
    sentences = [["q", w, "?"] for w in "abcdefghij"] * 3 + [["q", "a", "b", "?"]] * 4
    cv = cross_validate(sentences, [1, 2, 3], n_folds=4, seed=0)
    assert set(cv) == {1, 2, 3}
    assert all(len(values) == 4 and all(math.isfinite(v) for v in values) for values in cv.values())
    assert select_order({1: [10.0], 2: [5.0], 3: [4.98], 4: [5.2]}) == 2
    assert select_order({1: [10.0], 2: [5.0], 3: [4.0]}) == 3


def test_order_must_be_positive() -> None:
    with pytest.raises(ValueError):
        KneserNeyLM(0)


def _summary(lang: str, seen: int) -> dict:
    result = {
        "n_questions": 10,
        "oov_rate": 0.25,
        "perplexity": {"unigram": 50.0, "kn2": 12.0, "kn3": 11.04, "kn4": 11.5},
    }
    return {
        "lang": lang,
        "cross_validation": {"selected_order": 3},
        "data": {"validation_seen_questions": seen},
        "vocabulary": {"size": 700},
        "validation": {"all": result, "unseen": {**result, "n_questions": 10 - seen}},
    }


def test_table_has_a_row_per_language_and_an_unseen_row_only_when_needed() -> None:
    table = language_model_table_latex(
        [_summary("ar", seen=0), _summary("te", seen=4)], generated_by="test"
    )
    assert r"Lang. & $n$ & $|V|$ & OOV\,\% & 1 & 2 & 3 & 4 \\" in table
    rows = [line for line in table.splitlines() if line.endswith(r"\\")][2:]
    assert rows == [
        r"Arabic & 10 & 700 & 25.0 & 50.0 & 12.0 & \textbf{11.0} & 11.5 \\",
        r"Telugu & 10 & 700 & 25.0 & 50.0 & 12.0 & \textbf{11.0} & 11.5 \\",
        r"\quad unseen & 6 &  & 25.0 & 50.0 & 12.0 & \textbf{11.0} & 11.5 \\",
    ]
