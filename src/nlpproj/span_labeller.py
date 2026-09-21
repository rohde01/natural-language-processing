"""Part 3: a question-conditioned sequence labeller for answer spans.

Model
-----
A log-linear classifier scores the labels O, B and I for each context token. It
follows the Lab 2 token classifier, with the question added to the input:

    p(y | question, context, i)  from  w_y . phi(question, context, i),  y in {O, B, I}

It is trained by stochastic gradient descent on log-loss over every token of every
training context (scikit-learn's ``SGDClassifier``, one binary classifier per label,
probabilities normalised). Unanswerable training contexts are all O, so the model also
learns when to label nothing. There is no class weighting: it would inflate B and I,
and the decoder below would then answer almost every question.

Features phi(question, context, i)
----------------------------------
Context features, which are all the context-only ablation sees:

* the token, lower-cased; its shape (``Xxxxx``, ``dddd``); its class
  (:data:`TOKEN_CLASSES`: year, number, month name, English number word,
  punctuation, capitalised, lower-case, other script);
* the previous and next token and their classes, with sequence-boundary markers;
* the token's position (index bucket), its sentence (count of ``.``/``!``/``?``
  tokens before it, bucketed) and whether it is inside parentheses.

The question is represented by ``lang=<ar|ko|te>`` and ``q=<token>`` for each distinct
case-folded question token from the project tokeniser (punctuation removed). No list of
interrogatives is written by hand; which question tokens matter is learned. Each
question feature is conjoined with the token's class, position bucket, sentence
bucket, previous class and next class (and, with ``prev_word_conjunctions``, the
previous word). Every context token receives these conjunctions. Changing the question
therefore changes the feature vector, and so the label scores, of every context token,
which is what the description requires of a question-conditioned labeller. With
``use_question=False`` they are omitted.

Feature strings are hashed into ``n_features`` dimensions with ``FeatureHasher``
(no alternating sign). A vocabulary over roughly 750,000 training tokens with about 50
features each would be slow to build and is not needed.

Decoding
--------
Each context's token log-probabilities go through
:func:`nlpproj.bio.decode_single_span`: exact MAP decoding over valid BIO sequences
with at most one span. The output is empty unless the best span scores higher than
the all-O sequence. There is no tuned threshold.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from nlpproj.baselines import ENGLISH_NUMBER_WORDS
from nlpproj.bio import B, BioExample, I, O, SpanDecision, decode_single_span
from nlpproj.tokenization import DIGIT, PUNCT, char_class, token_class, word_tokenize

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

TOKEN_CLASSES = ("year", "number", "month", "numword", "punct", "cap", "lower", "other")
MONTHS = frozenset(
    "january february march april may june july august september october november december".split()
)
YEAR = re.compile(r"1[0-9]{3}|20[0-9]{2}")
SENTENCE_END = frozenset({".", "!", "?"})
POSITION_EDGES = (0, 1, 2, 3, 5, 10, 20, 50, 100)
SENTENCE_EDGES = (0, 1, 2, 3, 5)
LOG_PROB_FLOOR = np.log(1e-12)
# Hashing dimension of the evaluated labeller: 2.3M distinct training features with the
# previous-word conjunctions. It is the default, so a labeller built with the defaults
# is the one in the report.
N_FEATURES = 2**24


def token_category(token: str) -> str:
    """One of :data:`TOKEN_CLASSES` for a context token."""
    cls = token_class(token)
    if cls == DIGIT:
        return "year" if YEAR.fullmatch(token) else "number"
    if cls == PUNCT:
        return "punct"
    if cls == "latin":
        lower = token.lower()
        if lower in MONTHS:
            return "month"
        if lower in ENGLISH_NUMBER_WORDS:
            return "numword"
        return "cap" if token[0].isupper() else "lower"
    return "other"


def word_shape(token: str, *, max_repeat: int = 4, max_length: int = 8) -> str:
    """``Paris`` -> ``Xxxxx``, ``1959`` -> ``dddd``; runs capped at ``max_repeat``."""
    out: list[str] = []
    for char in token:
        cls = char_class(char)
        if cls == "mark":
            continue
        if cls == "latin":
            symbol = "X" if char.isupper() else "x"
        elif cls == DIGIT:
            symbol = "d"
        elif cls == PUNCT:
            symbol = char
        else:
            symbol = "o"
        if len(out) >= max_repeat and all(s == symbol for s in out[-max_repeat:]):
            continue
        out.append(symbol)
    return "".join(out)[:max_length]


def bucket(value: int, edges: Sequence[int]) -> str:
    for edge in edges:
        if value <= edge:
            return str(edge)
    return f">{edges[-1]}"


def question_features(question: str, lang: str) -> list[str]:
    """``lang=...`` plus ``q=<token>`` for each distinct case-folded question token."""
    tokens = [token.casefold() for token in word_tokenize(question) if token_class(token) != PUNCT]
    return [f"lang={lang}", *(f"q={token}" for token in dict.fromkeys(tokens))]


@dataclass
class QuestionConditionedLabeller:
    """Log-linear O/B/I token classifier with question x token conjunctions (see module)."""

    use_question: bool = True
    prev_word_conjunctions: bool = False
    alpha: float = 1e-6
    epochs: int = 15
    seed: int = 0
    n_features: int = N_FEATURES

    n_train_examples: int = field(default=0, init=False)
    n_train_tokens: int = field(default=0, init=False)
    train_seconds: float = field(default=0.0, init=False)

    @classmethod
    def from_results(
        cls, summary: dict, model: str = "question_conditioned", *, seed: int = 0
    ) -> QuestionConditionedLabeller:
        """An unfitted labeller with a model's settings from ``part3-span-labelling.json``.

        ``summary`` is the parsed results file and ``model`` a key of its ``models``.
        The recorded run keeps the template and L2 strength under the model's
        ``config``, and the epochs and hashing dimension, which the models share,
        under ``training``. Later runs record all of them in ``config``. Use this, not
        the defaults, to rebuild the frozen labeller for the challenge set.
        """
        training = summary["training"]
        settings = {"epochs": training["epochs"], "n_features": training["n_features"]}
        settings.update(summary["models"][model]["config"])
        return cls(**settings, seed=seed)

    def __post_init__(self) -> None:
        self._hasher = FeatureHasher(
            n_features=self.n_features, input_type="string", alternate_sign=False
        )
        self._classifier: SGDClassifier | None = None

    # -- features -------------------------------------------------------------------

    def token_features(self, question: str, lang: str, tokens: Sequence[str]) -> list[list[str]]:
        """The feature strings of every context token, in order."""
        n = len(tokens)
        lowers = [token.lower() for token in tokens]
        classes = [token_category(token) for token in tokens]
        conditioning = question_features(question, lang) if self.use_question else []
        rows: list[list[str]] = []
        sentence = depth = 0
        for k, token in enumerate(tokens):
            if k > 0 and tokens[k - 1] in SENTENCE_END:
                sentence += 1
            if token == "(":
                depth += 1
            prev_word = lowers[k - 1] if k > 0 else "<s>"
            prev_class = classes[k - 1] if k > 0 else "<s>"
            next_word = lowers[k + 1] if k + 1 < n else "</s>"
            next_class = classes[k + 1] if k + 1 < n else "</s>"
            position = "pos=" + bucket(k, POSITION_EDGES)
            sent = "sent=" + bucket(sentence, SENTENCE_EDGES)
            features = [
                "bias",
                "w=" + lowers[k],
                "shape=" + word_shape(token),
                "class=" + classes[k],
                "prev=" + prev_word,
                "next=" + next_word,
                "prevclass=" + prev_class,
                "nextclass=" + next_class,
                position,
                sent,
                "paren=" + ("1" if depth > 0 else "0"),
            ]
            if conditioning:
                context_parts = [
                    "class=" + classes[k],
                    position,
                    sent,
                    "prevclass=" + prev_class,
                    "nextclass=" + next_class,
                ]
                if self.prev_word_conjunctions:
                    context_parts.append("prev=" + prev_word)
                features.extend(f"{q}&{c}" for q in conditioning for c in context_parts)
            rows.append(features)
            if token == ")":
                depth = max(0, depth - 1)
        return rows

    def featurise(
        self,
        questions: Sequence[str],
        langs: Sequence[str],
        token_lists: Sequence[Sequence[str]],
    ) -> tuple[csr_matrix, list[int]]:
        """Hashed feature matrix with one row per context token, and the token counts."""
        if not (len(questions) == len(langs) == len(token_lists)):
            raise ValueError("questions, langs and token_lists must have the same length")
        lengths = [len(tokens) for tokens in token_lists]
        rows = itertools.chain.from_iterable(
            self.token_features(q, lang, tokens)
            for q, lang, tokens in zip(questions, langs, token_lists, strict=True)
        )
        return self._hasher.transform(rows), lengths

    # -- training -------------------------------------------------------------------

    def fit_features(self, features: csr_matrix, labels: np.ndarray) -> QuestionConditionedLabeller:
        start = perf_counter()
        classifier = SGDClassifier(
            loss="log_loss",
            alpha=self.alpha,
            max_iter=self.epochs,
            tol=None,
            random_state=self.seed,
        )
        classifier.fit(features, labels)
        if list(classifier.classes_) != [O, B, I]:
            raise ValueError(f"training labels must contain O, B and I, got {classifier.classes_}")
        self._classifier = classifier
        self.n_train_tokens = int(features.shape[0])
        self.train_seconds = perf_counter() - start
        return self

    def fit(
        self, questions: Sequence[str], langs: Sequence[str], examples: Sequence[BioExample]
    ) -> QuestionConditionedLabeller:
        features, _ = self.featurise(questions, langs, [example.tokens for example in examples])
        labels = np.fromiter(
            itertools.chain.from_iterable(example.labels for example in examples), dtype=np.int8
        )
        self.fit_features(features, labels)
        self.n_train_examples = len(examples)
        return self

    # -- prediction -----------------------------------------------------------------

    def log_probs_from_features(
        self, features: csr_matrix, lengths: Sequence[int]
    ) -> list[np.ndarray]:
        """Per-context ``(n, 3)`` arrays of log-probabilities in O, B, I order."""
        if self._classifier is None:
            raise RuntimeError("fit() must be called first")
        probs = self._classifier.predict_proba(features)
        log_probs = np.maximum(np.log(np.maximum(probs, 1e-300)), LOG_PROB_FLOOR)
        bounds = np.cumsum([0, *lengths])
        return [log_probs[bounds[k] : bounds[k + 1]] for k in range(len(lengths))]

    def decode(
        self,
        questions: Sequence[str],
        langs: Sequence[str],
        token_lists: Sequence[Sequence[str]],
    ) -> list[SpanDecision]:
        features, lengths = self.featurise(questions, langs, token_lists)
        return [decode_single_span(lp) for lp in self.log_probs_from_features(features, lengths)]

    # -- interpretation -------------------------------------------------------------

    def question_weights(
        self, question_tokens: Iterable[str], *, label: int = B, top: int = 10
    ) -> list[tuple[str, str, float]]:
        """Largest ``q=<token>&class=<class>`` weights for ``label`` minus those for O.

        Candidates are looked up through the same hash, so a weight can include
        colliding features. At 2^22 dimensions collisions are rare.
        """
        if self._classifier is None:
            raise RuntimeError("fit() must be called first")
        candidates = [
            (token, cls) for token in dict.fromkeys(question_tokens) for cls in TOKEN_CLASSES
        ]
        if not candidates:
            return []
        hashed = self._hasher.transform([[f"q={token}&class={cls}"] for token, cls in candidates])
        columns = hashed.indices[hashed.indptr[:-1]]
        coef = self._classifier.coef_
        weights = coef[label, columns] - coef[O, columns]
        order = np.argsort(-weights, kind="stable")[:top]
        return [(candidates[r][0], candidates[r][1], float(weights[r])) for r in order]
