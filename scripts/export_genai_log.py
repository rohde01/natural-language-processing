#!/usr/bin/env python3
"""Export a Claude Code session as a generative-AI interaction log.

The project description requires complete logs of all project-related AI
interactions in ``genai-logs/``. Run this at milestones -- when a task is finished
or a week wraps up -- rather than leaving every session to October.

    uv run python scripts/export_genai_log.py --list
    uv run python scripts/export_genai_log.py --member kvb125 --topic part2-data-report

Redaction of personal data is permitted and every redaction is marked inline. There
is deliberately no content filter: you choose which session and time window to
export, not which parts of it to keep.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nlpproj.genai_log import (  # noqa: E402
    DEFAULT_REDACTIONS,
    PATH_REDACTION,
    Counters,
    RedactionRule,
    find_sessions,
    log_filename,
    parse_session,
    project_dir_for,
    render,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
COURSE_REPO = REPO_ROOT.parent / "nlp-course"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", help="created_by identifier, e.g. kvb125")
    parser.add_argument("--topic", help="kebab-case topic, e.g. part2-data-report")
    parser.add_argument("--session", help="session id or path to a .jsonl transcript")
    parser.add_argument("--date", default=date.today().isoformat(), help="YYYY-MM-DD")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "genai-logs")
    parser.add_argument("--list", action="store_true", help="list sessions and exit")
    parser.add_argument(
        "--since",
        help="only include messages at or after this ISO timestamp prefix, e.g. 2026-09-07",
    )
    parser.add_argument("--until", help="only include messages at or before this ISO prefix")
    parser.add_argument(
        "--redact",
        action="append",
        default=[],
        metavar="REGEX=REASON",
        help="extra redaction rule; repeatable",
    )
    parser.add_argument(
        "--redact-home-path",
        action="store_true",
        help="also redact the absolute home directory path",
    )
    parser.add_argument(
        "--tool-result-limit",
        type=int,
        default=4000,
        help="characters of each tool output to keep; the rest is marked as truncated",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="keep tool outputs in full, no truncation",
    )
    return parser.parse_args()


def resolve_session(args: argparse.Namespace, sessions: list[Path]) -> Path | None:
    if not args.session:
        return sessions[0] if sessions else None
    candidate = Path(args.session)
    if candidate.is_file():
        return candidate
    return next((p for p in sessions if p.stem == args.session), None)


def build_rules(args: argparse.Namespace) -> tuple[RedactionRule, ...]:
    rules = list(DEFAULT_REDACTIONS)
    if args.redact_home_path:
        rules.append(PATH_REDACTION)
    for raw in args.redact:
        pattern, _, reason = raw.partition("=")
        if not pattern or not reason:
            raise SystemExit(f"--redact expects REGEX=REASON, got {raw!r}")
        rules.append(RedactionRule(re.compile(pattern), reason))
    return tuple(rules)


def main() -> int:
    args = parse_args()
    project_dirs = [project_dir_for(REPO_ROOT), project_dir_for(COURSE_REPO)]
    sessions = find_sessions(project_dirs)

    if args.list:
        if not sessions:
            print("No transcripts found in:")
            for directory in project_dirs:
                print(f"  {directory}")
            return 1
        print(f"{len(sessions)} session(s), newest first:\n")
        for path in sessions:
            events, meta = parse_session(path, Counters())
            first = next((e.text for e in events if e.kind == "prompt"), "")
            summary = " ".join(first.split())[:70]
            print(f"  {path.stem}  {meta.get('started', '')[:19]}  {len(events):5d} items")
            print(f"      {summary}{'...' if len(summary) == 70 else ''}")
        return 0

    if not args.member or not args.topic:
        raise SystemExit("--member and --topic are required (or use --list)")

    session = resolve_session(args, sessions)
    if session is None:
        raise SystemExit(f"No transcript found for session {args.session!r}")

    counters = Counters()
    events, meta = parse_session(session, counters)
    if args.since:
        events = [e for e in events if e.timestamp >= args.since]
    if args.until:
        events = [e for e in events if e.timestamp[: len(args.until)] <= args.until]
    if not events:
        raise SystemExit("No messages in the selected range.")

    text = render(
        events,
        meta,
        counters,
        member=args.member,
        topic=args.topic,
        rules=build_rules(args),
        tool_result_limit=None if args.full else args.tool_result_limit,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / log_filename(args.date, args.member, args.topic)
    out.write_text(text, encoding="utf-8")

    print(f"Wrote {out.relative_to(REPO_ROOT)} ({len(text):,} chars)")
    print(f"  session      {session.stem}")
    print(f"  items        {len(events)}")
    print(f"  redactions   {counters.total_redactions()}")
    print(f"  truncations  {counters.truncations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
