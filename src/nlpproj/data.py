"""Loading the project dataset restricted to the three core languages.

The Hugging Face dataset ``coastalcph/tydi_xor_rc`` contains seven question languages
plus a four-example English ``test`` split. The project description restricts the
mandatory training and validation experiments to Arabic, Korean and Telugu, so every
loader here filters to those by default. Nothing else in the package reads the raw
dataset directly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from datasets import Dataset, load_dataset

DATASET_ID = "coastalcph/tydi_xor_rc"

LANGS: tuple[str, ...] = ("ar", "ko", "te")
LANG_NAMES = {"ar": "Arabic", "ko": "Korean", "te": "Telugu"}

SPLITS: tuple[str, ...] = ("train", "validation")

COLUMNS = (
    "question",
    "context",
    "lang",
    "answerable",
    "answer_start",
    "answer",
    "answer_inlang",
)


def load_split(split: str, langs: Sequence[str] = LANGS) -> Dataset:
    """Load one split of the dataset, keeping only questions in ``langs``."""
    dataset = load_dataset(DATASET_ID, split=split)
    wanted = frozenset(langs)
    return dataset.filter(lambda row: row["lang"] in wanted)


def load_frames(
    splits: Sequence[str] = SPLITS, langs: Sequence[str] = LANGS
) -> dict[str, pd.DataFrame]:
    """Load ``splits`` as pandas frames keyed by split name, with a ``split`` column."""
    frames: dict[str, pd.DataFrame] = {}
    for split in splits:
        frame = load_split(split, langs).to_pandas()
        frame.insert(0, "split", split)
        frames[split] = frame.reset_index(drop=True)
    return frames


def seen_questions(questions: Sequence[str], reference: Iterable[str]) -> np.ndarray:
    """Whether each question occurs verbatim in ``reference``, e.g. the training questions.

    No question--context pair occurs in both splits, but some questions do, paired with
    other contexts, and most Telugu unanswerable validation rows are among them (see
    :func:`nlpproj.data_report.questions_seen_in_training`). A model that reads the
    question can score those rows by memorising the question, so the evaluation also
    reports the rows whose question is unseen.
    """
    known = frozenset(reference)
    return np.fromiter((q in known for q in questions), dtype=bool, count=len(questions))
