"""Loading the project dataset restricted to the three core languages.

The Hugging Face dataset ``coastalcph/tydi_xor_rc`` contains seven question languages
plus a four-example English ``test`` split. The project description restricts the
mandatory training and validation experiments to Arabic, Korean and Telugu, so every
loader here filters to those by default. Nothing else in the package reads the raw
dataset directly.
"""

from __future__ import annotations

from collections.abc import Sequence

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
