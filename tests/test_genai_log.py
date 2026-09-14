"""Tests for the generative-AI log exporter.

The exporter's whole job is to be trustworthy, so these tests focus on the property
that matters: nothing disappears without a visible marker and an accurate count.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from nlpproj.genai_log import (
    DEFAULT_REDACTIONS,
    Counters,
    RedactionRule,
    log_filename,
    parse_session,
    project_dir_for,
    redact,
    render,
    truncate,
)


def write_transcript(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return path


def record(type_: str, content, **extra) -> dict:
    return {
        "type": type_,
        "timestamp": extra.pop("timestamp", "2026-09-07T10:00:00Z"),
        "cwd": "/repo",
        "gitBranch": "main",
        "message": {"role": type_, "content": content, **extra.pop("message_extra", {})},
        **extra,
    }


def test_parse_session_keeps_every_block_in_order(tmp_path: Path) -> None:
    path = write_transcript(
        tmp_path / "s.jsonl",
        [
            record("user", "write the data report"),
            record(
                "assistant",
                [
                    {"type": "thinking", "thinking": "consider the splits"},
                    {"type": "text", "text": "Here is the plan."},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
                ],
                message_extra={"model": "claude-opus-5"},
            ),
            record("user", [{"type": "tool_result", "content": "a\nb"}]),
            {"type": "attachment", "note": "ignored"},
            {"type": "queue-operation"},
        ],
    )
    events, meta = parse_session(path, Counters())

    assert [e.kind for e in events] == [
        "prompt",
        "thinking",
        "response",
        "tool_use",
        "tool_result",
    ]
    assert meta["model"] == "claude-opus-5"
    assert meta["git_branch"] == "main"
    assert events[0].text == "write the data report"
    assert events[3].tool_name == "Bash"


def test_system_reminders_are_omitted_but_marked(tmp_path: Path) -> None:
    path = write_transcript(
        tmp_path / "s.jsonl",
        [record("user", "do it <system-reminder>injected noise</system-reminder> please")],
    )
    counters = Counters()
    events, _ = parse_session(path, counters)

    assert counters.system_reminders == 1
    assert "injected noise" not in events[0].text
    assert "[OMITTED: system-reminder" in events[0].text
    assert "not written by a group member" in events[0].text


def test_redaction_marks_every_hit_and_counts_it() -> None:
    counters = Counters()
    text = redact(
        "mail me at a.b@example.com or c@d.org, token ghp_" + "x" * 20,
        DEFAULT_REDACTIONS,
        counters,
    )
    assert "example.com" not in text
    assert "ghp_" not in text
    assert text.count("[REDACTED: email address]") == 2
    assert "[REDACTED: GitHub token]" in text
    assert counters.redactions["email address"] == 2
    assert counters.total_redactions() == 3


def test_custom_redaction_rule_is_applied() -> None:
    counters = Counters()
    rule = RedactionRule(__import__("re").compile(r"CPR-\d+"), "national id")
    assert redact("id CPR-123456", (rule,), counters) == "id [REDACTED: national id]"


def test_truncation_reports_the_number_of_omitted_characters() -> None:
    counters = Counters()
    out = truncate("x" * 100, 10, counters)
    assert out.startswith("x" * 10)
    assert "[TRUNCATED: 90 chars of tool output omitted]" in out
    assert counters.truncations == 1
    assert counters.truncated_chars == 90

    counters = Counters()
    assert truncate("short", None, counters) == "short"
    assert counters.truncations == 0


def test_render_footer_totals_match_the_events(tmp_path: Path) -> None:
    path = write_transcript(
        tmp_path / "s.jsonl",
        [
            record("user", "reach me at x@y.dk"),
            record("assistant", [{"type": "text", "text": "ok"}]),
            record("user", [{"type": "tool_result", "content": "z" * 50}]),
        ],
    )
    counters = Counters()
    events, meta = parse_session(path, counters)
    out = render(
        events,
        meta,
        counters,
        member="kvb125",
        topic="part2",
        rules=DEFAULT_REDACTIONS,
        tool_result_limit=10,
    )

    assert "Prompts from group member : 1" in out
    assert "Assistant responses       : 1" in out
    assert "Tool results              : 1" in out
    assert "Total items               : 3" in out
    assert "Redactions applied (1 total)" in out
    assert "email address: 1" in out
    assert "Tool outputs truncated    : 1 (40 chars)" in out
    assert "x@y.dk" not in out


def test_project_dir_and_filename_conventions(tmp_path: Path) -> None:
    # The transcript directory name is the *resolved* repo path with separators
    # dashed out, so the expected value differs per platform: Windows resolves a
    # bare "/a/b" onto the current drive and uses backslashes plus a drive colon.
    if os.name == "nt":
        assert project_dir_for(Path(r"C:\a\b")).name == "C--a-b"
        assert project_dir_for(Path(r"C:\my_projects\nlp.v2")).name == "C--my-projects-nlp-v2"
    else:
        assert project_dir_for(Path("/a/b")).name == "-a-b"
        # Every non-alphanumeric character is dashed, not only the separators.
        assert project_dir_for(Path("/a/my_proj.v2/b c/Ørsted")).name == "-a-my-proj-v2-b-c--rsted"
    assert log_filename("2026-09-07", "kvb125", "part2-data") == "2026-09-07-kvb125-part2-data.txt"


def test_skipped_record_types_are_counted_and_reported(tmp_path: Path) -> None:
    path = write_transcript(
        tmp_path / "s.jsonl",
        [
            record("user", "hello"),
            {"type": "attachment", "note": "n"},
            {"type": "attachment", "note": "n"},
            {"type": "queue-operation"},
            "not-json-object",
        ],
    )
    counters = Counters()
    events, meta = parse_session(path, counters)

    assert counters.skipped == {"attachment": 2, "queue-operation": 1}
    out = render(
        events,
        meta,
        counters,
        member="kvb125",
        topic="t",
        rules=(),
        tool_result_limit=None,
    )
    assert "Non-conversation records skipped" in out
    assert "attachment: 2" in out
    assert "queue-operation: 1" in out
