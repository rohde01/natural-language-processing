"""Authoring and assembly helpers for the group challenge set.

Each group member authors their own shard under ``data/challenge/<member>.json`` so
that two people never edit the same file. ``scripts/build_challenge.py`` merges the
shards into the single ``challenge.json`` that the course validator expects.

The schema is defined by the course repository; see
``nlp-course/student_starter/validate_challenge.py`` for the authoritative rules.
This module never reimplements validation -- it only makes records easier to author
correctly, above all the ``answer_start`` offsets, which must index the context
exactly.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = frozenset(
    {
        "id",
        "pair_id",
        "created_by",
        "question",
        "context",
        "lang",
        "answerable",
        "answer_start",
        "answer",
        "source_url",
    }
)

Record = dict[str, Any]

# The five minimal alterations of docs/part8-predictions.md, stored in an extra
# ``alteration`` field of both records of a pair (the course validator allows extra fields).
ALTERATIONS = ("entity", "relation", "ordinal", "time", "role")


def make_pair(
    *,
    pair_id: str,
    created_by: str,
    context: str,
    lang: str,
    source_url: str,
    answerable_question: str,
    answer: str,
    unanswerable_question: str,
    answer_occurrence: int = 0,
    alteration: str | None = None,
) -> list[Record]:
    """Build one matched answerable/unanswerable pair sharing a single context.

    ``answer_start`` is derived from ``context`` rather than typed by hand, because
    the validator rejects any record where ``context[start:start + len(answer)]``
    differs from ``answer``.

    ``answer_occurrence`` selects which occurrence to point at when the answer
    string appears more than once in the context.

    ``alteration`` names how the unanswerable twin differs (one of :data:`ALTERATIONS`).
    """
    if alteration is not None and alteration not in ALTERATIONS:
        raise ValueError(f"pair {pair_id!r}: unknown alteration {alteration!r}")
    if not answer:
        raise ValueError(f"pair {pair_id!r}: answer must be non-empty")

    starts = _find_all(context, answer)
    if not starts:
        raise ValueError(f"pair {pair_id!r}: answer {answer!r} does not occur in the context")
    if answer_occurrence >= len(starts):
        raise ValueError(
            f"pair {pair_id!r}: answer occurs {len(starts)} time(s), "
            f"cannot select occurrence {answer_occurrence}"
        )
    if len(starts) > 1 and answer_occurrence == 0:
        raise ValueError(
            f"pair {pair_id!r}: answer {answer!r} occurs {len(starts)} times; "
            f"pass answer_occurrence explicitly to choose one"
        )

    shared = {
        "pair_id": pair_id,
        "created_by": created_by,
        "context": context,
        "lang": lang,
        "source_url": source_url,
    }
    if alteration is not None:
        shared["alteration"] = alteration
    return [
        {
            **shared,
            "id": f"{pair_id}-answerable",
            "question": answerable_question,
            "answerable": True,
            "answer_start": starts[answer_occurrence],
            "answer": answer,
        },
        {
            **shared,
            "id": f"{pair_id}-unanswerable",
            "question": unanswerable_question,
            "answerable": False,
            "answer_start": -1,
            "answer": "",
        },
    ]


def _find_all(haystack: str, needle: str) -> list[int]:
    starts: list[int] = []
    index = haystack.find(needle)
    while index != -1:
        starts.append(index)
        index = haystack.find(needle, index + 1)
    return starts


def shared_word_runs(context: str, corpus: Iterable[str], n: int = 12) -> list[int]:
    """Indices of the ``corpus`` passages that share a run of ``n`` words with ``context``.

    Used to check that a challenge context is not a TyDi passage (or part of one); words
    are compared case-folded, on whitespace.
    """
    words = context.casefold().split()
    runs = {tuple(words[k : k + n]) for k in range(len(words) - n + 1)}
    hits = []
    for index, passage in enumerate(corpus):
        other = passage.casefold().split()
        if any(tuple(other[k : k + n]) in runs for k in range(len(other) - n + 1)):
            hits.append(index)
    return hits


def load_shards(directory: Path) -> dict[Path, list[Record]]:
    """Load every ``*.json`` shard in ``directory``, keyed by path."""
    shards: dict[Path, list[Record]] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: invalid JSON ({error})") from error
        if not isinstance(records, list):
            raise ValueError(f"{path}: shard must contain a JSON array")
        shards[path] = records
    return shards


def merge_shards(shards: dict[Path, list[Record]]) -> list[Record]:
    """Concatenate shards into one deterministically ordered record list.

    Ordering is by ``(pair_id, id)`` so that the merged file has a stable diff no
    matter which shard changed.
    """
    merged: list[Record] = []
    seen: dict[str, Path] = {}
    for path, records in shards.items():
        for record in records:
            record_id = record.get("id") if isinstance(record, dict) else None
            if isinstance(record_id, str):
                if record_id in seen:
                    raise ValueError(
                        f"duplicate id {record_id!r} in {path} (already in {seen[record_id]})"
                    )
                seen[record_id] = path
            merged.append(record)
    return sorted(merged, key=lambda r: (str(r.get("pair_id", "")), str(r.get("id", ""))))


def write_challenge(records: list[Record], path: Path) -> None:
    """Write the merged challenge set as UTF-8 JSON with a trailing newline."""
    path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
