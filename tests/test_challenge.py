"""Tests for the challenge-set authoring helpers.

The important test is `test_generated_pair_passes_course_validator`: it runs the
vendored, byte-identical course validator over records built by `make_pair`, so a
green test means the teaching team's validator accepts what we author.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from nlpproj.challenge import (  # noqa: E402
    load_shards,
    make_pair,
    merge_shards,
    shared_word_runs,
    write_challenge,
)
from validate_challenge import validate_records  # noqa: E402

CONTEXT = "The Øresund Bridge opened on 1 July 2000 and connects Copenhagen with Malmö."

PAIR_KWARGS = {
    "pair_id": "bridge",
    "created_by": "member-a",
    "context": CONTEXT,
    "lang": "da",
    "source_url": "https://en.wikipedia.org/wiki/%C3%98resund_Bridge",
    "answerable_question": "Hvornår åbnede Øresundsbroen?",
    "answer": "1 July 2000",
    "unanswerable_question": "Hvornår lukkede Øresundsbroen?",
}


def test_make_pair_derives_correct_answer_offset() -> None:
    answerable, unanswerable = make_pair(**PAIR_KWARGS)

    start = answerable["answer_start"]
    assert CONTEXT[start : start + len(answerable["answer"])] == "1 July 2000"
    assert answerable["answerable"] is True
    assert unanswerable["answerable"] is False
    assert unanswerable["answer_start"] == -1
    assert unanswerable["answer"] == ""


def test_make_pair_shares_metadata_across_the_pair() -> None:
    answerable, unanswerable = make_pair(**PAIR_KWARGS)
    for field in ("context", "lang", "created_by", "source_url", "pair_id"):
        assert answerable[field] == unanswerable[field]
    assert answerable["id"] != unanswerable["id"]


def test_make_pair_rejects_answer_absent_from_context() -> None:
    with pytest.raises(ValueError, match="does not occur"):
        make_pair(**{**PAIR_KWARGS, "answer": "2 July 2000"})


def test_make_pair_requires_explicit_occurrence_when_answer_is_ambiguous() -> None:
    context = "Malmö and Malmö again."
    with pytest.raises(ValueError, match="occurs 2 times"):
        make_pair(**{**PAIR_KWARGS, "context": context, "answer": "Malmö"})

    answerable, _ = make_pair(
        **{**PAIR_KWARGS, "context": context, "answer": "Malmö", "answer_occurrence": 1}
    )
    assert answerable["answer_start"] == context.rfind("Malmö")


def test_generated_pair_passes_course_validator() -> None:
    records = make_pair(**PAIR_KWARGS)
    assert validate_records(records, expected_per_member=2) == []


def test_merge_shards_is_deterministic_and_rejects_duplicate_ids(tmp_path: Path) -> None:
    a = make_pair(**PAIR_KWARGS)
    b = make_pair(
        **{
            **PAIR_KWARGS,
            "pair_id": "arrival",
            "created_by": "member-b",
            "answer": "Copenhagen",
            "answerable_question": "Hvilken by forbinder broen?",
            "unanswerable_question": "Hvor mange biler krydser broen dagligt?",
        }
    )
    (tmp_path / "member-b.json").write_text(json.dumps(b), encoding="utf-8")
    (tmp_path / "member-a.json").write_text(json.dumps(a), encoding="utf-8")

    merged = merge_shards(load_shards(tmp_path))
    assert [r["id"] for r in merged] == [
        "arrival-answerable",
        "arrival-unanswerable",
        "bridge-answerable",
        "bridge-unanswerable",
    ]
    assert validate_records(merged, expected_per_member=2) == []

    (tmp_path / "member-c.json").write_text(json.dumps(a), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        merge_shards(load_shards(tmp_path))


def test_write_challenge_round_trips_non_ascii(tmp_path: Path) -> None:
    out = tmp_path / "challenge.json"
    write_challenge(make_pair(**PAIR_KWARGS), out)
    assert "Øresundsbroen" in out.read_text(encoding="utf-8")
    assert json.loads(out.read_text(encoding="utf-8"))[0]["lang"] == "da"


def test_make_pair_records_the_alteration_on_both_records() -> None:
    records = make_pair(**PAIR_KWARGS, alteration="relation")
    assert [r["alteration"] for r in records] == ["relation", "relation"]
    assert not validate_records(records, expected_per_member=2)


def test_make_pair_rejects_an_unknown_alteration() -> None:
    with pytest.raises(ValueError, match="unknown alteration"):
        make_pair(**PAIR_KWARGS, alteration="negation")


def test_shared_word_runs_finds_copied_passages_only() -> None:
    passage = " ".join(f"w{k}" for k in range(30))
    copied = "Prefix words. " + " ".join(f"W{k}" for k in range(5, 20))
    unrelated = " ".join(f"v{k}" for k in range(30))
    assert shared_word_runs(copied, [unrelated, passage]) == [1]
    assert shared_word_runs(" ".join(f"w{k}" for k in range(11)), [passage]) == []
