"""Part 2 answerability baselines: majority class and a deterministic rule.

Both predict ``True`` for *answerable* and ``False`` for *unanswerable*, matching the
dataset's ``answerable`` column, and both are evaluated with
:mod:`nlpproj.evaluation` like every later model.

Majority class
--------------
Estimated from the training split. The three core languages all have "answerable" as
the majority class in training, so fitting one global majority or one per language
gives the same predictor; the global one is used and the report says so.

Rule-based classifier
---------------------
Deterministic, uses only the question and the context, and no labelled validation
examples and no trained model. Its design was informed by inspecting the *training*
split (which the protocol reserves for fitting) -- in particular by the observation
that every Arabic and Korean unanswerable training example is a yes/no question --
but it contains no fitted parameters: every list and threshold below is stated in
the source and explained in the report.

The core rule is linguistic rather than lexical: in an *extractive* setting a polar
(yes/no) question has no answer span, so it is predicted unanswerable. Two lexical
cues that were also examined -- script-invariant anchor overlap and expected
answer type -- are kept as an optional variant so that the report can show what they
contribute (very little: see ``scripts/run_baselines.py``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from nlpproj.tokenization import DIGIT, PUNCT, token_class, word_tokenize

ANSWERABLE = True
UNANSWERABLE = False


class MajorityClassAnswerability:
    """Predict the most frequent training label for every example."""

    def __init__(self) -> None:
        self.majority: bool | None = None
        self.counts: Counter[bool] = Counter()

    def fit(self, labels: Iterable[bool]) -> MajorityClassAnswerability:
        self.counts = Counter(bool(label) for label in labels)
        if not self.counts:
            raise ValueError("cannot fit a majority class on no labels")
        # Ties resolve to "answerable"; they do not occur in this data.
        self.majority = self.counts[True] >= self.counts[False]
        return self

    def predict(self, n: int) -> list[bool]:
        if self.majority is None:
            raise RuntimeError("fit() must be called first")
        return [self.majority] * n


# --------------------------------------------------------------------------------------
# Polar-question detection
# --------------------------------------------------------------------------------------
#
# Arabic: the particle هل introduces a yes/no question. Matched as a whole token.
#
# Korean: a question with no interrogative word whose final word carries a
# verb-final interrogative ending (-는가/-은가/-ㄴ가, -나요, -ㄹ까, -습니까, -는지 ...) is
# polar. Elliptical wh-questions such as "중국에서 가장 긴 해변은?" ("The longest beach
# in China?") end in a topic marker, not a verbal ending, and are not matched. The
# interrogative list includes the contracted forms 어딘(가요), 누군(가요), 언젠(가요).
#
# Telugu: interrogative words form the e-series (ఎవరు, ఏది, ఎప్పుడు, ఎక్కడ, ఎన్ని, ...);
# a question with no word starting in ఎ/ఏ whose final word ends in the polar suffix
# -ా (ఉందా "is there?", కాదా "is it not?") is polar. Using "starts with ఎ/ఏ" as the
# interrogative test is deliberately loose: it can only suppress the polar reading,
# never trigger it.

ARABIC_POLAR_PARTICLES: tuple[str, ...] = ("هل",)

KOREAN_WH: tuple[str, ...] = (
    "무엇", "무슨", "뭐", "뭘", "뭔", "누구", "누가", "누군", "언제", "언젠", "어디", "어딘",
    "몇", "며칠", "얼마", "어느", "어떤", "어떻게", "어떠", "왜",
)  # fmt: skip
KOREAN_POLAR_ENDINGS: tuple[str, ...] = (
    "가", "가요", "나요", "까", "까요", "니까", "는지", "은지", "나", "니", "냐", "죠",
)  # fmt: skip

TELUGU_WH_INITIALS: tuple[str, ...] = ("ఎ", "ఏ")
TELUGU_POLAR_SUFFIX = "ా"  # vowel sign AA


def _content_tokens(question: str) -> list[str]:
    return [token for token in word_tokenize(question) if token_class(token) != PUNCT]


def is_polar_question(question: str, lang: str) -> bool:
    """Language-specific yes/no question detector; see the comment block above."""
    tokens = _content_tokens(question)
    if not tokens:
        return False
    if lang == "ar":
        return any(token in ARABIC_POLAR_PARTICLES for token in tokens)
    if lang == "ko":
        if any(marker in question for marker in KOREAN_WH):
            return False
        return tokens[-1].endswith(KOREAN_POLAR_ENDINGS)
    if lang == "te":
        if any(token.startswith(TELUGU_WH_INITIALS) for token in tokens):
            return False
        return tokens[-1].endswith(TELUGU_POLAR_SUFFIX)
    return False


# --------------------------------------------------------------------------------------
# Optional lexical cues
# --------------------------------------------------------------------------------------

WHEN_MARKERS: dict[str, tuple[str, ...]] = {
    "ar": ("متى", "أي عام", "أي سنة", "اي عام", "اي سنة"),
    "ko": ("언제", "언젠", "몇 년", "몇년", "몇 월"),
    "te": ("ఎప్పుడు", "ఎప్పటి", "ఏ సంవత్సరం", "ఏ ఏడాది"),
}
HOW_MANY_MARKERS: dict[str, tuple[str, ...]] = {
    "ar": ("كم",),
    "ko": ("몇", "얼마"),
    "te": ("ఎన్ని", "ఎంత"),
}
# English contexts frequently spell small numbers out ("seven stages", "two consorts").
ENGLISH_NUMBER_WORDS: frozenset[str] = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand million billion trillion first second "
    "third fourth fifth sixth seventh eighth ninth tenth once twice half dozen".split()
)


@dataclass
class RuleDecision:
    """A prediction together with the rule that produced it, for the error analysis."""

    answerable: bool
    reason: str
    anchors: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class RuleBasedAnswerability:
    """Deterministic answerability rules over the question and context.

    Rule 1 -- *polar question*. If :func:`is_polar_question` fires, predict
    **unanswerable**: a yes/no question has no extractable answer span.

    With ``lexical_cues=True`` two further rules apply, in order:

    Rule 2 -- *anchor mismatch*. Latin-script question tokens of at least
    ``min_anchor_length`` characters are looked up, case-folded, among the context
    tokens. If the question has such anchors and none occurs, predict
    **unanswerable**. (Digits are not used as anchors: a year in a question is
    usually a temporal frame -- "as of 2019" -- rather than something the passage must
    mention, and English contexts write small numbers as words or Roman numerals.)

    Rule 3 -- *expected answer type*. If the question asks *when* or *how many* and
    the context contains neither a digit nor an English number word, predict
    **unanswerable**.

    Otherwise predict **answerable**.
    """

    lexical_cues: bool = False
    min_anchor_length: int = 2

    def anchors(self, question: str) -> tuple[str, ...]:
        found = [
            token.casefold()
            for token in word_tokenize(question)
            if token_class(token) == "latin" and len(token) >= self.min_anchor_length
        ]
        return tuple(dict.fromkeys(found))  # unique, order-preserving

    def decide(self, question: str, context: str, lang: str) -> RuleDecision:
        if is_polar_question(question, lang):
            return RuleDecision(UNANSWERABLE, "polar-question")
        if not self.lexical_cues:
            return RuleDecision(ANSWERABLE, "default-answerable")

        context_tokens = word_tokenize(context)
        anchors = self.anchors(question)
        if anchors:
            context_set = {token.casefold() for token in context_tokens}
            if not any(anchor in context_set for anchor in anchors):
                return RuleDecision(UNANSWERABLE, "anchor-mismatch", anchors)

        context_has_number = any(
            token_class(token) == DIGIT or token.casefold() in ENGLISH_NUMBER_WORDS
            for token in context_tokens
        )
        if not context_has_number:
            if any(marker in question for marker in WHEN_MARKERS.get(lang, ())):
                return RuleDecision(UNANSWERABLE, "when-without-number", anchors)
            if any(marker in question for marker in HOW_MANY_MARKERS.get(lang, ())):
                return RuleDecision(UNANSWERABLE, "how-many-without-number", anchors)
        return RuleDecision(ANSWERABLE, "default-answerable", anchors)

    def decisions(
        self, questions: Sequence[str], contexts: Sequence[str], langs: Sequence[str]
    ) -> list[RuleDecision]:
        if not (len(questions) == len(contexts) == len(langs)):
            raise ValueError("questions, contexts and langs must have the same length")
        return [
            self.decide(q, c, lang) for q, c, lang in zip(questions, contexts, langs, strict=True)
        ]

    def predict(
        self, questions: Sequence[str], contexts: Sequence[str], langs: Sequence[str]
    ) -> list[bool]:
        return [d.answerable for d in self.decisions(questions, contexts, langs)]
