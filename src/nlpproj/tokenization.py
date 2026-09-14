"""Script-aware word tokenisation for mixed Arabic, Korean, Telugu and English text.

Why not ``re.findall(r"\\w+", text)``: Python's ``\\w`` matches alphanumerics only, and
Brahmic vowel signs such as Telugu U+0C3E are combining marks (Unicode category
``Mn``/``Mc``), not letters. ``\\w+`` therefore splits every Telugu word at every vowel
sign. Arabic diacritics are combining marks too. The tokeniser below is defined over
Unicode general categories instead, so a word is a maximal run of letters *and* marks.

The rules, in full:

1. Whitespace separates tokens and is discarded.
2. A maximal run of digits (category ``N*``) is one token.
3. A maximal run of letters (``L*``) of the *same script*, together with any combining
   marks (``M*``) attached to them, is one token. Script is read from the character's
   Unicode name (``ARABIC``, ``HANGUL``, ``TELUGU``, ``LATIN``, ...), so ``30년`` becomes
   ``30`` + ``년`` and ``NASA의`` becomes ``NASA`` + ``의``. Splitting on script changes is
   what makes digits and Latin-script names in a question comparable with the English
   context.
4. Every other character (punctuation, symbols) is a token on its own.

No stemming, no normalisation of Arabic orthography, and no morphological
segmentation: Korean particles stay attached to their eojeol. That is deliberate --
the same function is applied to all three languages and to the English contexts, and
the report explains what that means for the token counts.

:func:`word_tokenize_with_offsets` applies the same rules and also returns each token's
character offsets. It is the single implementation; :func:`word_tokenize` drops the
offsets. The Part 3 BIO labels are defined over these tokens (see :mod:`nlpproj.bio`).
"""

from __future__ import annotations

import unicodedata
from functools import cache

DIGIT = "digit"
PUNCT = "punct"
SPACE = "space"
OTHER_SCRIPT = "other"

# Scripts we name explicitly; every other letter script is grouped under OTHER_SCRIPT.
_KNOWN_SCRIPTS = frozenset({"LATIN", "ARABIC", "HANGUL", "TELUGU"})


@cache
def char_class(char: str) -> str:
    """Classify one character: ``digit``, ``punct``, ``space``, ``mark`` or a script name.

    Script names are lower-case (``latin``, ``arabic``, ``hangul``, ``telugu``, ``other``).
    Combining marks return ``"mark"`` and attach to whatever token precedes them.
    """
    category = unicodedata.category(char)
    if category[0] == "N":
        return DIGIT
    if category[0] == "M":
        return "mark"
    if category[0] == "L":
        name = unicodedata.name(char, "")
        script = name.split(" ", 1)[0] if name else ""
        return script.lower() if script in _KNOWN_SCRIPTS else OTHER_SCRIPT
    if category[0] == "Z" or char.isspace():
        return SPACE
    return PUNCT


def word_tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Tokens of ``text`` as ``(token, start, end)`` with ``text[start:end] == token``.

    The rules are those in the module docstring.
    """
    spans: list[tuple[int, int]] = []
    start: int | None = None  # start of the letter or digit run being built
    current_class: str | None = None

    for index, char in enumerate(text):
        cls = char_class(char)
        if cls in (SPACE, PUNCT):
            if start is not None:
                spans.append((start, index))
            start, current_class = None, None
            if cls == PUNCT:
                spans.append((index, index + 1))
        elif cls == "mark":
            if current_class is None:
                # A stray mark with nothing to attach to: keep it visible as its own token.
                spans.append((index, index + 1))
            # Otherwise the mark extends the current run.
        elif cls != current_class:
            if start is not None:
                spans.append((start, index))
            start, current_class = index, cls
    if start is not None:
        spans.append((start, len(text)))
    return [(text[s:e], s, e) for s, e in spans]


def word_tokenize(text: str) -> list[str]:
    """Split ``text`` into tokens according to the rules in the module docstring."""
    return [token for token, _, _ in word_tokenize_with_offsets(text)]


def token_class(token: str) -> str:
    """Class of a token produced by :func:`word_tokenize` (its first character's class)."""
    if not token:
        raise ValueError("empty token")
    return char_class(token[0])


def is_punctuation(token: str) -> bool:
    return token_class(token) == PUNCT
