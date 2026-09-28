"""Part 5: an interpretable learned answerability classifier.

Logistic regression over named binary features of the question and the context, in the
spirit of the course's Lab 3 (a bag-of-words linear classifier whose weights can be
read). Like the Part 2 baselines it predicts ``True`` for *answerable*; internally the
positive class is *unanswerable*, so a positive weight is evidence for abstaining.

Features
--------
Question (all variants):

* ``lang=<ar|ko|te>``;
* ``q=<token>`` for each distinct question token (the Part 4 tokens: the project
  tokeniser after deleting Unicode format characters, Latin case-folded);
* ``first=<token>`` and ``last=<token>``, the first and last non-punctuation tokens, and
  ``suf<k>=<chars>``, the last token's final ``k`` = 1, 2, 3 characters. Korean and
  Telugu mark yes/no questions with a verb-final ending (-나요, -ా) inside the last
  word, which a whole-word feature cannot generalise;
* ``qlen=<bucket>``, the number of question tokens.

Context (``use_context=True``): ``clen=<bucket>``, and whether the context contains a
year (``cyear``) or a number in digits or words (``cnum``).

Question x context interaction (``use_context=True``). Question and context share no
vocabulary except script-invariant anchors, so the interaction is of two kinds:

* ``anchors=<none|some|all>``: how many of the question's Latin-script words (two or
  more letters) and digit strings occur in the context, when the question has any;
* ``q=<token>&cyear=<0|1>`` and ``q=<token>&cnum=<0|1>``: every question token
  conjoined with the context's answer types, so the model can learn, for example, that
  a question containing 'when' over a passage without a year is unanswerable. This
  generalises the Part 2 rule's optional expected-answer-type cue from data.

With ``use_context=False`` only the question features are used: the question-only
ablation, which tests whether the classifier reads the passage at all.

The Part 2 rule's decision is not a feature, so the weights show whether the model
finds the yes/no signal by itself. Neither is the Part 4 language-model score: it
exists only for Telugu and Arabic, the scores of training questions are in-sample, and
on unseen questions it barely separates unanswerable rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from nlpproj.baselines import ENGLISH_NUMBER_WORDS
from nlpproj.language_model import lm_tokenize
from nlpproj.span_labeller import YEAR, bucket
from nlpproj.tokenization import DIGIT, PUNCT, token_class, word_tokenize

QUESTION_LENGTH_EDGES = (5, 8, 12, 16, 24)
CONTEXT_LENGTH_EDGES = (50, 100, 200, 400)
SUFFIX_LENGTHS = (1, 2, 3)


def question_tokens(question: str) -> list[str]:
    """The Part 4 question tokens (see :func:`nlpproj.language_model.lm_tokenize`)."""
    return lm_tokenize(question)


def question_features(question: str, lang: str) -> dict[str, float]:
    """Language, bag of question tokens, first/last token, suffixes and length."""
    tokens = question_tokens(question)
    content = [token for token in tokens if token_class(token) != PUNCT]
    features: dict[str, float] = {f"lang={lang}": 1.0}
    features.update({f"q={token}": 1.0 for token in tokens})
    if content:
        first, last = content[0], content[-1]
        features[f"first={first}"] = 1.0
        features[f"last={last}"] = 1.0
        for k in SUFFIX_LENGTHS:
            if len(last) > k:
                features[f"suf{k}={last[-k:]}"] = 1.0
    features["qlen=" + bucket(len(content), QUESTION_LENGTH_EDGES)] = 1.0
    return features


def anchors(question: str) -> set[str]:
    """Latin-script words of two or more letters, case-folded, and digit strings."""
    return {
        token.casefold()
        for token in word_tokenize(question)
        if (token_class(token) == "latin" and len(token) >= 2) or token_class(token) == DIGIT
    }


@dataclass(frozen=True)
class ContextSummary:
    """What the features need from a context: its length, answer types and word set."""

    n_tokens: int
    has_year: bool
    has_number: bool
    words: frozenset[str]

    @classmethod
    def of(cls, context: str) -> ContextSummary:
        tokens = word_tokenize(context)
        folded = [token.casefold() for token in tokens]
        return cls(
            n_tokens=len(tokens),
            has_year=any(YEAR.fullmatch(token) for token in tokens),
            has_number=any(
                token_class(token) == DIGIT or word in ENGLISH_NUMBER_WORDS
                for token, word in zip(tokens, folded, strict=True)
            ),
            words=frozenset(folded),
        )


def pair_features(
    question: str, context: ContextSummary, lang: str, *, use_context: bool = True
) -> dict[str, float]:
    """All features of one question--context pair (see the module docstring)."""
    features = question_features(question, lang)
    if not use_context:
        return features
    features["clen=" + bucket(context.n_tokens, CONTEXT_LENGTH_EDGES)] = 1.0
    cyear, cnum = int(context.has_year), int(context.has_number)
    features[f"cyear={cyear}"] = 1.0
    features[f"cnum={cnum}"] = 1.0
    found = anchors(question)
    if found:
        hits = len(found & context.words)
        match = "none" if hits == 0 else "all" if hits == len(found) else "some"
        features[f"anchors={match}"] = 1.0
    for token in dict.fromkeys(question_tokens(question)):
        features[f"q={token}&cyear={cyear}"] = 1.0
        features[f"q={token}&cnum={cnum}"] = 1.0
    return features


@dataclass
class LogisticAnswerability:
    """L2-regularised logistic regression over :func:`pair_features`.

    ``C`` is the inverse regularisation strength, chosen on validation. Classes are
    weighted inversely to their training frequency (``class_weight="balanced"``), since
    only 5.7% of training examples are unanswerable; the decision threshold is 0.5.
    The solver (lbfgs) is deterministic, so there is no seed.
    """

    use_context: bool = True
    C: float = 1.0
    class_weight: str | None = "balanced"
    max_iter: int = 5000

    n_train_examples: int = field(default=0, init=False)
    n_features: int = field(default=0, init=False)
    train_seconds: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._vectorizer = DictVectorizer(sparse=True)
        self._classifier: LogisticRegression | None = None

    def featurise(
        self,
        questions: Sequence[str],
        contexts: Sequence[ContextSummary],
        langs: Sequence[str],
    ) -> list[dict[str, float]]:
        if not (len(questions) == len(contexts) == len(langs)):
            raise ValueError("questions, contexts and langs must have the same length")
        return [
            pair_features(q, c, lang, use_context=self.use_context)
            for q, c, lang in zip(questions, contexts, langs, strict=True)
        ]

    def fit(
        self,
        questions: Sequence[str],
        contexts: Sequence[ContextSummary],
        langs: Sequence[str],
        answerable: Sequence[bool],
    ) -> LogisticAnswerability:
        start = perf_counter()
        features = self._vectorizer.fit_transform(self.featurise(questions, contexts, langs))
        unanswerable = ~np.asarray(answerable, dtype=bool)
        classifier = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=self.max_iter
        )
        classifier.fit(features, unanswerable)
        self._classifier = classifier
        self.n_train_examples = len(questions)
        self.n_features = int(features.shape[1])
        self.train_seconds = perf_counter() - start
        return self

    def prob_unanswerable(
        self,
        questions: Sequence[str],
        contexts: Sequence[ContextSummary],
        langs: Sequence[str],
    ) -> np.ndarray:
        if self._classifier is None:
            raise RuntimeError("fit() must be called first")
        features = self._vectorizer.transform(self.featurise(questions, contexts, langs))
        return self._classifier.predict_proba(features)[:, 1]

    def predict(
        self,
        questions: Sequence[str],
        contexts: Sequence[ContextSummary],
        langs: Sequence[str],
    ) -> list[bool]:
        """``True`` for answerable, as the baselines."""
        return [bool(p < 0.5) for p in self.prob_unanswerable(questions, contexts, langs)]

    def weights(self) -> dict[str, float]:
        """Every feature's weight; positive weights are evidence for *unanswerable*."""
        if self._classifier is None:
            raise RuntimeError("fit() must be called first")
        names = self._vectorizer.get_feature_names_out()
        return dict(zip(names, self._classifier.coef_[0].tolist(), strict=True))

    def top_features(
        self, k: int = 15, *, prefix: str | None = None
    ) -> dict[str, list[tuple[str, float]]]:
        """The ``k`` strongest features for each class, optionally only those with ``prefix``."""
        items = [
            (name, weight)
            for name, weight in self.weights().items()
            if prefix is None or name.startswith(prefix)
        ]
        items.sort(key=lambda item: item[1])
        return {"unanswerable": items[::-1][:k], "answerable": items[:k]}
