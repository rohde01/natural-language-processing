"""Part 4: n-gram language models of the questions.

The description asks each member for one language-model experiment on the questions of
one language. It needs an explicit tokenisation and unknown-token strategy, is trained on
the training questions only, and reports per-token perplexity on the validation
questions of the same language. Everything in this module is shared by the members'
experiments; the language is a parameter of ``scripts/run_language_model.py``.

Tokenisation
------------
:func:`lm_tokenize` is the project tokeniser (:mod:`nlpproj.tokenization`), applied after
deleting Unicode format characters (category ``Cf``: zero-width non-joiner and joiner,
left-to-right mark, ...). They are invisible, but the project tokeniser treats them as
punctuation, so a zero-width non-joiner inside a Telugu word would split the word and
become a token of its own. Latin-script tokens are case-folded. Punctuation stays, so
the question mark is a token.

Sequences and unknown tokens
----------------------------
A question with tokens w_1 .. w_T is scored as ``<s>``^(n-1) w_1 .. w_T ``</s>``. The model
predicts every token and the end marker, never ``<s>``. The vocabulary is fixed from the
training questions: the types seen at least ``min_count`` (2) times. Every other token,
in training and at test time, becomes ``<unk>``. Training singletons therefore teach the
model how often an unseen word turns up, and in which contexts. The threshold is fixed
in advance and never tuned: perplexity falls whenever more types become ``<unk>``, so it
cannot be chosen by perplexity.

Smoothing
---------
:class:`KneserNeyLM` is interpolated Kneser-Ney (Kneser and Ney 1995; Chen and Goodman
1999). For a history h, with h' the history without its first word,

    p_k(w | h) = ( max(c_k(h, w) - D_k, 0) + D_k * T_k(h) * p_{k-1}(w | h') ) / S_k(h),

where S_k(h) sums c_k(h, .) and T_k(h) counts the words with c_k(h, w) > 0. A history
never seen at order k passes p_{k-1} through unchanged, and the recursion ends in the
uniform distribution over the vocabulary, p_0(w) = 1 / |V|. The highest order counts
n-grams. Lower orders count, for each n-gram, the distinct words seen before it
(continuation counts), except that n-grams starting with ``<s>`` keep their raw counts,
because nothing can precede ``<s>`` (as in KenLM; Heafield et al. 2013). Each order has
one discount, D_k = n1 / (n1 + 2 n2), from the numbers of order-k n-grams with count 1
and 2 (the estimate of Ney et al. 1994 that Chen and Goodman use), so nothing is tuned.

Perplexity
----------
Per-token perplexity over a set of questions is exp(-(1/N) sum_i log p(w_i | h_i)),
pooled over every predicted token, ``</s>`` included, of every question.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from nlpproj.data import LANG_NAMES
from nlpproj.tokenization import token_class, word_tokenize

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"
MIN_COUNT = 2
# Tokens that close a question. Together with </s> they are nearly free to predict,
# which is worth knowing when reading a per-token perplexity.
QUESTION_MARKS = frozenset({"?", "\u061f", "\uff1f"})  # ASCII, Arabic, full-width


def normalise(text: str) -> str:
    """Delete Unicode format characters (category ``Cf``), which are invisible."""
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def lm_tokenize(text: str) -> list[str]:
    """Tokens for the language models: see "Tokenisation" in the module docstring."""
    return [
        token.casefold() if token_class(token) == "latin" else token
        for token in word_tokenize(normalise(text))
    ]


def distinct(questions: Iterable[str]) -> list[str]:
    """The distinct questions, in order of first occurrence.

    The dataset repeats a question once per passage it is paired with, and a language
    model scores questions, not question-passage pairs.
    """
    return list(dict.fromkeys(questions))


@dataclass(frozen=True)
class Vocabulary:
    """The word types a model predicts by name; everything else is ``<unk>``."""

    types: frozenset[str]
    min_count: int = MIN_COUNT

    @classmethod
    def fit(cls, sentences: Iterable[Sequence[str]], min_count: int = MIN_COUNT) -> Vocabulary:
        counts = Counter(token for sentence in sentences for token in sentence)
        return cls(frozenset(t for t, c in counts.items() if c >= min_count), min_count)

    def map(self, tokens: Sequence[str]) -> list[str]:
        return [token if token in self.types else UNK for token in tokens]

    def is_known(self, token: str) -> bool:
        return token in self.types

    @property
    def predictable(self) -> frozenset[str]:
        """Everything a model can predict: the known types, ``<unk>`` and ``</s>``."""
        return self.types | {UNK, EOS}

    def __len__(self) -> int:
        return len(self.predictable)


class UniformLM:
    """Every predictable symbol equally likely; its perplexity is exactly |V|."""

    def fit(self, sentences: Iterable[Sequence[str]], vocabulary: Vocabulary) -> UniformLM:
        self.vocabulary = vocabulary
        return self

    def token_logprobs(self, tokens: Sequence[str]) -> list[float]:
        return [-math.log(len(self.vocabulary))] * (len(tokens) + 1)


class UnigramLM:
    """Maximum-likelihood unigram model over the mapped training tokens and ``</s>``.

    Unsmoothed: a predictable symbol that never occurs in training gets probability 0.
    On the project data every known type occurs at least twice, and ``<unk>`` and
    ``</s>`` occur too.
    """

    def fit(self, sentences: Iterable[Sequence[str]], vocabulary: Vocabulary) -> UnigramLM:
        self.vocabulary = vocabulary
        self.counts: Counter[str] = Counter()
        for sentence in sentences:
            self.counts.update(vocabulary.map(sentence))
            self.counts[EOS] += 1
        self.total = sum(self.counts.values())
        return self

    def token_logprobs(self, tokens: Sequence[str]) -> list[float]:
        return [
            _log(self.counts[token] / self.total) for token in [*self.vocabulary.map(tokens), EOS]
        ]


class KneserNeyLM:
    """Interpolated Kneser-Ney n-gram model; see "Smoothing" in the module docstring."""

    def __init__(self, order: int) -> None:
        if order < 1:
            raise ValueError(f"order must be at least 1, got {order}")
        self.order = order

    def fit(self, sentences: Iterable[Sequence[str]], vocabulary: Vocabulary) -> KneserNeyLM:
        n = self.order
        self.vocabulary = vocabulary
        # raw[k][gram]: occurrences of each order-k n-gram that ends in a predicted token.
        raw: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(n + 1)]
        for sentence in sentences:
            padded = [BOS] * (n - 1) + vocabulary.map(sentence) + [EOS]
            for i in range(n - 1, len(padded)):
                for k in range(1, n + 1):
                    raw[k][tuple(padded[i - k + 1 : i + 1])] += 1

        self._counts: list[dict[tuple[str, ...], dict[str, int]]] = [{}]
        self._totals: list[dict[tuple[str, ...], int]] = [{}]
        self.discounts: list[float] = [0.0]
        for k in range(1, n + 1):
            if k == n:
                adjusted = dict(raw[k])
            else:
                # Distinct words seen before each order-k n-gram. Every order-k n-gram
                # ends in a predicted token, so it has at least one order-(k+1)
                # extension, if only <s>.
                left: Counter[tuple[str, ...]] = Counter(gram[1:] for gram in raw[k + 1])
                adjusted = {
                    gram: count if gram[0] == BOS else left[gram] for gram, count in raw[k].items()
                }
            table: dict[tuple[str, ...], dict[str, int]] = defaultdict(dict)
            for gram, count in adjusted.items():
                table[gram[:-1]][gram[-1]] = count
            self._counts.append(dict(table))
            self._totals.append({h: sum(words.values()) for h, words in table.items()})
            self.discounts.append(_discount(adjusted.values()))
        return self

    def prob(self, word: str, history: Sequence[str]) -> float:
        """p(word | history) for an already mapped ``word`` and ``history``.

        Only the last ``order - 1`` history tokens are used, and a shorter history is
        padded on the left with ``<s>``, as at the start of a question.
        """
        history = (BOS,) * max(0, self.order - 1 - len(history)) + tuple(history)
        p = 1.0 / len(self.vocabulary)
        for k in range(1, self.order + 1):
            h = history[len(history) - (k - 1) :] if k > 1 else ()
            words = self._counts[k].get(h)
            if not words:
                continue
            d = self.discounts[k]
            p = (max(words.get(word, 0) - d, 0.0) + d * len(words) * p) / self._totals[k][h]
        return p

    def token_logprobs(self, tokens: Sequence[str]) -> list[float]:
        """Natural-log probability of each token of ``tokens`` and then of ``</s>``."""
        n = self.order
        padded = [BOS] * (n - 1) + self.vocabulary.map(tokens) + [EOS]
        return [
            _log(self.prob(padded[i], padded[i - n + 1 : i])) for i in range(n - 1, len(padded))
        ]


def _discount(counts: Iterable[int]) -> float:
    """D = n1 / (n1 + 2 n2), or 0.5 when no n-gram occurs exactly once (toy data only)."""
    histogram = Counter(counts)
    n1, n2 = histogram[1], histogram[2]
    return n1 / (n1 + 2 * n2) if n1 else 0.5


def _log(p: float) -> float:
    return math.log(p) if p > 0 else -math.inf


def perplexity(logprobs: Iterable[float]) -> float:
    """exp of the mean negative log-probability; infinite if any token had probability 0."""
    values = list(logprobs)
    if not values:
        raise ValueError("no tokens to score")
    return math.exp(-math.fsum(values) / len(values))


def fold_indices(n_items: int, n_folds: int, seed: int) -> list[list[int]]:
    """Shuffle ``range(n_items)`` with ``seed`` and deal it into ``n_folds`` folds."""
    order = np.random.default_rng(seed).permutation(n_items).tolist()
    return [sorted(order[f::n_folds]) for f in range(n_folds)]


def cross_validate(
    sentences: Sequence[Sequence[str]],
    orders: Sequence[int],
    *,
    n_folds: int = 5,
    seed: int = 0,
    min_count: int = MIN_COUNT,
) -> dict[int, list[float]]:
    """Held-out per-token perplexity of a Kneser-Ney model of each order, per fold.

    Each fold's vocabulary and models are estimated from the other folds only, so the
    orders are compared under one vocabulary per fold.
    """
    folds = fold_indices(len(sentences), n_folds, seed)
    results: dict[int, list[float]] = {order: [] for order in orders}
    for held_out in folds:
        held = set(held_out)
        train = [s for i, s in enumerate(sentences) if i not in held]
        test = [sentences[i] for i in held_out]
        vocabulary = Vocabulary.fit(train, min_count)
        for order in orders:
            model = KneserNeyLM(order).fit(train, vocabulary)
            results[order].append(
                perplexity(lp for sentence in test for lp in model.token_logprobs(sentence))
            )
    return results


def select_order(cv: dict[int, list[float]], tolerance: float = 0.01) -> int:
    """The lowest order whose mean held-out perplexity is within ``tolerance`` of the best."""
    means = {order: float(np.mean(values)) for order, values in cv.items()}
    best = min(means.values())
    return min(order for order, mean in means.items() if mean <= best * (1 + tolerance))


# --------------------------------------------------------------------------------------
# LaTeX
# --------------------------------------------------------------------------------------

TABLE_ORDERS = (2, 3, 4)


def language_model_table_latex(summaries: Sequence[dict], *, generated_by: str) -> str:
    """One row per language (and one for its unseen questions, if any were seen in training).

    ``summaries`` are the results files of ``scripts/run_language_model.py``. Columns:
    distinct validation questions, |V|, the share of validation word tokens that are
    unknown, and the per-token perplexity of the unigram baseline and the Kneser-Ney
    models, with the order chosen by cross-validation in bold. A uniform model's
    perplexity is |V|.
    """
    orders = [f"KN-{k}" for k in TABLE_ORDERS]
    lines = [
        f"% GENERATED by {generated_by} -- edit the script, not this file.\n",
        r"\begin{tabular}{lrrrr" + "r" * len(orders) + "}",
        r"\toprule",
        rf" & & & & \multicolumn{{{1 + len(orders)}}}{{c}}{{Perplexity}} \\",
        rf"\cmidrule(lr){{5-{5 + len(orders)}}}",
        r"Lang. & $n$ & $|V|$ & OOV\,\% & Unigram & " + " & ".join(orders) + r" \\",
        r"\midrule",
    ]
    for summary in summaries:
        selected = summary["cross_validation"]["selected_order"]
        subsets = [("all", LANG_NAMES.get(summary["lang"], summary["lang"]))]
        if summary["data"]["validation_seen_questions"]:
            subsets.append(("unseen", r"\quad unseen"))
        for subset, label in subsets:
            result = summary["validation"][subset]
            cells = [
                label,
                str(result["n_questions"]),
                str(summary["vocabulary"]["size"]) if subset == "all" else "",
                f"{100 * result['oov_rate']:.1f}",
                f"{result['perplexity']['unigram']:.1f}",
            ]
            for k in TABLE_ORDERS:
                value = f"{result['perplexity'][f'kn{k}']:.1f}"
                cells.append(rf"\textbf{{{value}}}" if k == selected else value)
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"
