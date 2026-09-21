"""The tokeniser must keep Brahmic and Arabic combining marks inside their words."""

from __future__ import annotations

import pytest

from nlpproj.tokenization import (
    char_class,
    is_punctuation,
    word_tokenize,
    word_tokenize_with_offsets,
)


def test_telugu_vowel_signs_stay_inside_words() -> None:
    question = "ఒరెగాన్ రాష్ట్రంలోని అతిపెద్ద నగరం ఏది ?"
    assert word_tokenize(question) == ["ఒరెగాన్", "రాష్ట్రంలోని", "అతిపెద్ద", "నగరం", "ఏది", "?"]


def test_arabic_words_and_question_mark() -> None:
    assert word_tokenize("ما هي عاصمة فرنسا؟") == ["ما", "هي", "عاصمة", "فرنسا", "؟"]


def test_arabic_diacritics_attach_to_word() -> None:
    # U+064E (fatha) is a combining mark; it must not split the word.
    assert word_tokenize("كَتَبَ") == ["كَتَبَ"]


def test_korean_eojeol_kept_whole_but_split_from_digits_and_latin() -> None:
    assert word_tokenize("30년 전쟁의 승자는 누구인가?") == [
        "30",
        "년",
        "전쟁의",
        "승자는",
        "누구인가",
        "?",
    ]
    assert word_tokenize("NASA의 설립") == ["NASA", "의", "설립"]


def test_english_punctuation_and_numbers() -> None:
    assert word_tokenize("Portland is the U.S. state's 2nd-largest (1959).") == [
        "Portland", "is", "the", "U", ".", "S", ".", "state", "'", "s", "2", "nd", "-",
        "largest", "(", "1959", ")", ".",
    ]  # fmt: skip


def test_whitespace_variants_are_separators() -> None:
    assert word_tokenize("a\tb\nc  d") == ["a", "b", "c", "d"]
    assert word_tokenize("") == []
    assert word_tokenize("   ") == []


def test_char_classes() -> None:
    assert char_class("a") == "latin"
    assert char_class("ب") == "arabic"
    assert char_class("한") == "hangul"
    assert char_class("త") == "telugu"
    assert char_class("ా") == "mark"  # Telugu vowel sign AA
    assert char_class("7") == "digit"
    assert char_class("?") == "punct"
    assert char_class("я") == "other"


def test_is_punctuation() -> None:
    assert is_punctuation("?")
    assert is_punctuation("؟")
    assert not is_punctuation("ఏది")
    assert not is_punctuation("2019")


@pytest.mark.parametrize(
    "text",
    [
        "ఒరెగాన్ రాష్ట్రంలోని అతిపెద్ద నగరం ఏది ?",
        "كَتَبَ ما هي عاصمة فرنسا؟",
        "30년 전쟁의 승자는 누구인가?",
        "Portland is the U.S. state's 2nd-largest (1959).",
        "Hyderabad (Telugu: హైదరాబాదు) is the capital.\n\tNext line",
        "ా stray mark, then text",
        "",
    ],
)
def test_offsets_slice_the_text_and_cover_every_non_space_character_once(text: str) -> None:
    # word_tokenize is defined as the tokens of word_tokenize_with_offsets, so comparing
    # the two would prove nothing. Check what the offsets must satisfy instead: each
    # slices out its token, tokens do not overlap and come in order, and only
    # whitespace falls between them, so no character is dropped or counted twice.
    previous_end = 0
    for token, start, end in word_tokenize_with_offsets(text):
        assert text[start:end] == token and token
        assert start >= previous_end
        assert not text[previous_end:start].strip(), (text, previous_end, start)
        previous_end = end
    assert not text[previous_end:].strip()


def test_offsets_of_a_small_english_example() -> None:
    assert word_tokenize_with_offsets("Ada (1815),") == [
        ("Ada", 0, 3),
        ("(", 4, 5),
        ("1815", 5, 9),
        (")", 9, 10),
        (",", 10, 11),
    ]
