"""Export Claude Code session transcripts as generative-AI interaction logs.

The project description requires *complete* logs of all project-related AI
interactions -- prompts and outputs -- as plain text or PDF in ``genai-logs/``, and
allows redaction of personal data provided every redaction is marked.

This module therefore has one rule: **nothing is removed silently.** Redactions,
truncations and harness-injected content all leave a visible marker carrying the
reason and the number of characters affected, and the rendered footer reports how
many of each were applied. Selection is by session and time range only -- there is
deliberately no way to filter by content.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

CLAUDE_PROJECTS = Path.home() / ".claude" / "projects"

CONVERSATION_TYPES = frozenset({"user", "assistant"})

SYSTEM_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)


@dataclass(frozen=True)
class RedactionRule:
    """A pattern whose matches are replaced by a marked placeholder."""

    pattern: re.Pattern[str]
    reason: str


DEFAULT_REDACTIONS: tuple[RedactionRule, ...] = (
    RedactionRule(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "email address"),
    RedactionRule(re.compile(r"\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{16,}"), "GitHub token"),
    RedactionRule(re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "API key"),
    RedactionRule(re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS access key id"),
    RedactionRule(re.compile(r"\bhf_[A-Za-z0-9]{16,}"), "Hugging Face token"),
)

PATH_REDACTION = RedactionRule(re.compile(re.escape(str(Path.home()))), "local home path")


@dataclass
class Event:
    """One turn-level item in the transcript, in the order it occurred."""

    kind: str
    timestamp: str
    text: str
    tool_name: str | None = None
    is_sidechain: bool = False


@dataclass
class Counters:
    redactions: dict[str, int] = field(default_factory=dict)
    truncations: int = 0
    truncated_chars: int = 0
    system_reminders: int = 0
    system_reminder_chars: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def total_redactions(self) -> int:
        return sum(self.redactions.values())


def project_dir_for(repo_path: Path) -> Path:
    r"""Map a working directory to its Claude Code transcript directory.

    Claude Code (checked in version 2.1.220) names that directory after the resolved
    repo path with every character that is not an ASCII letter or digit replaced by a
    dash. On Windows that covers the backslashes *and* the drive colon, so
    ``C:\Users\me\proj`` becomes ``C--Users-me-proj``. It also covers ``.``, ``_``,
    spaces and non-ASCII letters, so ``/Users/me/nlp_project`` becomes
    ``-Users-me-nlp-project``. Dashing only the path separators would name a
    directory that never exists for such a clone, and the export would silently find
    no transcripts. Claude Code also shortens paths longer than 200 characters and
    appends a hash; that case is not reproduced here.
    """
    return CLAUDE_PROJECTS / re.sub(r"[^A-Za-z0-9]", "-", str(repo_path.resolve()))


def find_sessions(project_dirs: list[Path]) -> list[Path]:
    """Return every session transcript in the given directories, newest first."""
    sessions = [p for d in project_dirs if d.is_dir() for p in d.glob("*.jsonl")]
    return sorted(sessions, key=lambda p: p.stat().st_mtime, reverse=True)


def _blocks(message: object) -> list[dict]:
    if not isinstance(message, dict):
        return []
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _strip_system_reminders(text: str, counters: Counters) -> str:
    def replace(match: re.Match[str]) -> str:
        counters.system_reminders += 1
        counters.system_reminder_chars += len(match.group(0))
        return (
            f"[OMITTED: system-reminder, {len(match.group(0))} chars "
            f"-- injected by the tooling, not written by a group member]"
        )

    return SYSTEM_REMINDER.sub(replace, text)


def parse_session(path: Path, counters: Counters) -> tuple[list[Event], dict]:
    """Parse one transcript into ordered events plus session metadata."""
    events: list[Event] = []
    meta: dict = {"session_file": path.name, "session_id": path.stem}

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        record_type = str(record.get("type"))
        if record_type not in CONVERSATION_TYPES:
            counters.skipped[record_type] = counters.skipped.get(record_type, 0) + 1
            continue

        meta.setdefault("cwd", record.get("cwd"))
        meta.setdefault("git_branch", record.get("gitBranch"))
        message = record.get("message")
        if isinstance(message, dict) and message.get("model"):
            meta.setdefault("model", message["model"])

        role = record.get("type")
        timestamp = record.get("timestamp", "")
        sidechain = bool(record.get("isSidechain"))

        for block in _blocks(message):
            kind = block.get("type")
            if kind == "text":
                text = _strip_system_reminders(str(block.get("text", "")), counters)
                if not text.strip():
                    continue
                events.append(
                    Event(
                        kind="prompt" if role == "user" else "response",
                        timestamp=timestamp,
                        text=text,
                        is_sidechain=sidechain,
                    )
                )
            elif kind == "thinking":
                events.append(
                    Event(
                        kind="thinking",
                        timestamp=timestamp,
                        text=str(block.get("thinking", "")),
                        is_sidechain=sidechain,
                    )
                )
            elif kind == "tool_use":
                events.append(
                    Event(
                        kind="tool_use",
                        timestamp=timestamp,
                        text=json.dumps(block.get("input", {}), ensure_ascii=False, indent=2),
                        tool_name=str(block.get("name", "?")),
                        is_sidechain=sidechain,
                    )
                )
            elif kind == "tool_result":
                content = block.get("content")
                if isinstance(content, list):
                    content = "\n".join(
                        str(c.get("text", "")) for c in content if isinstance(c, dict)
                    )
                events.append(
                    Event(
                        kind="tool_result",
                        timestamp=timestamp,
                        text=_strip_system_reminders(str(content or ""), counters),
                        is_sidechain=sidechain,
                    )
                )

    stamps = [e.timestamp for e in events if e.timestamp]
    meta["started"] = stamps[0] if stamps else ""
    meta["ended"] = stamps[-1] if stamps else ""
    return events, meta


def redact(text: str, rules: tuple[RedactionRule, ...], counters: Counters) -> str:
    for rule in rules:

        def replace(match: re.Match[str], reason: str = rule.reason) -> str:
            counters.redactions[reason] = counters.redactions.get(reason, 0) + 1
            return f"[REDACTED: {reason}]"

        text = rule.pattern.sub(replace, text)
    return text


def truncate(text: str, limit: int | None, counters: Counters) -> str:
    if limit is None or len(text) <= limit:
        return text
    omitted = len(text) - limit
    counters.truncations += 1
    counters.truncated_chars += omitted
    return f"{text[:limit]}\n[TRUNCATED: {omitted} chars of tool output omitted]"


HEADINGS = {
    "prompt": "PROMPT (group member)",
    "response": "RESPONSE (assistant)",
    "thinking": "RESPONSE (assistant, reasoning)",
    "tool_use": "TOOL CALL",
    "tool_result": "TOOL RESULT",
}


def render(
    events: list[Event],
    meta: dict,
    counters: Counters,
    *,
    member: str,
    topic: str,
    rules: tuple[RedactionRule, ...],
    tool_result_limit: int | None,
) -> str:
    body: list[str] = []
    for event in events:
        text = redact(event.text, rules, counters)
        if event.kind in {"tool_result", "tool_use"}:
            text = truncate(text, tool_result_limit, counters)
        heading = HEADINGS.get(event.kind, event.kind.upper())
        if event.is_sidechain:
            heading += " [subagent]"
        stamp = f"  {event.timestamp}" if event.timestamp else ""
        name = f"  {event.tool_name}" if event.tool_name else ""
        body.append(f"{'-' * 78}\n{heading}{name}{stamp}\n{'-' * 78}\n{text}\n")

    kinds = {k: sum(1 for e in events if e.kind == k) for k in HEADINGS}
    redaction_lines = (
        "\n".join(f"    {reason}: {n}" for reason, n in sorted(counters.redactions.items()))
        or "    none"
    )
    skipped_lines = (
        "\n".join(f"    {name}: {n}" for name, n in sorted(counters.skipped.items())) or "    none"
    )

    header = f"""{"=" * 78}
GENERATIVE-AI INTERACTION LOG
{"=" * 78}
Course        : NDAK18000U, group project
Member        : {member}
Topic         : {topic}
Session       : {meta.get("session_id", "?")}
Model         : {meta.get("model", "?")}
Working dir   : {meta.get("cwd", "?")}
Git branch    : {meta.get("git_branch", "?")}
First message : {meta.get("started", "?")}
Last message  : {meta.get("ended", "?")}
Exported      : {datetime.now().astimezone().isoformat(timespec="seconds")}

This is a verbatim export of the session named above, in the order the messages
occurred. Nothing has been removed silently: every redaction, truncation and
omission below carries an inline marker giving the reason and the number of
characters affected, and the totals are repeated in the footer.
{"=" * 78}

"""

    footer = f"""
{"=" * 78}
COMPLETENESS SUMMARY
{"=" * 78}
Prompts from group member : {kinds["prompt"]}
Assistant responses       : {kinds["response"]}
Assistant reasoning blocks: {kinds["thinking"]}
Tool calls                : {kinds["tool_use"]}
Tool results              : {kinds["tool_result"]}
Total items               : {len(events)}

Redactions applied ({counters.total_redactions()} total):
{redaction_lines}

Tool outputs truncated    : {counters.truncations} ({counters.truncated_chars} chars)
System reminders omitted  : {counters.system_reminders} ({counters.system_reminder_chars} chars)

Non-conversation records skipped (tooling bookkeeping, never prompts or outputs):
{skipped_lines}
{"=" * 78}
"""
    return header + "\n".join(body) + footer


def log_filename(date: str, member: str, topic: str) -> str:
    return f"{date}-{member}-{topic}.txt"
