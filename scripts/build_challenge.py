#!/usr/bin/env python3
"""Merge per-member challenge shards into challenge.json and validate the result.

Each group member owns one shard under ``data/challenge/<member>.json``, so the two
of us never edit the same file and never hit a merge conflict on the challenge set.
This script concatenates the shards, writes ``challenge.json`` and then runs the
vendored course validator on it.

Usage:
    uv run python scripts/build_challenge.py
    uv run python scripts/build_challenge.py --expected-per-member 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nlpproj.challenge import load_shards, merge_shards, write_challenge  # noqa: E402
from validate_challenge import validate_records  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shard-dir",
        type=Path,
        default=REPO_ROOT / "data" / "challenge",
        help="directory holding per-member *.json shards",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "challenge.json",
        help="path of the merged challenge set",
    )
    parser.add_argument(
        "--expected-per-member",
        type=int,
        default=10,
        help=(
            "records required per created_by value. Part 8 of the project description "
            "requires exactly 5 matched pairs (10 records) per member."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    shards = load_shards(args.shard_dir)
    if not shards:
        print(f"No shards found in {args.shard_dir}. Nothing to build.")
        return 1

    for path, records in shards.items():
        print(f"  {path.name}: {len(records)} record(s)")

    merged = merge_shards(shards)
    if not merged:
        print("\nAll shards are empty; nothing to validate.")
        return 1

    errors = validate_records(merged, expected_per_member=args.expected_per_member)
    if errors:
        print(f"\nChallenge set is invalid ({len(errors)} problem(s)); {args.out} not written:")
        for error in errors:
            print(f"- {error}")
        return 1

    write_challenge(merged, args.out)
    print(f"\nWrote {args.out} with {len(merged)} valid record(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
