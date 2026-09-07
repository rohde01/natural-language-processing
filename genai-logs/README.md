# Generative-AI logs

**This is a graded submission requirement, not bookkeeping.** From the project
description, under *Organization*:

> if you used generative AI, complete logs of all project-related interactions with
> each system (prompts and outputs). Include them as PDF or plain-text files in a
> `genai-logs` directory in the submitted ZIP. You may redact personal data, but mark
> every redaction. If you did not use generative AI, state this in the declaration;
> no logs are then required.

And under *Generative AI*:

> You remain responsible for understanding, testing and verifying every submitted
> line of code, claim and result. [...] Declare every use and submit complete logs as
> required under Organization; undeclared AI-assisted code or text is not permitted.

## What this means for us

We use an agent for most of the code, so **every session is a deliverable**. Export
as you go — reconstructing months of sessions in late October is not realistic, and
an incomplete log is an undeclared use.

## Exporting

List the sessions available on this machine:

```bash
uv run python scripts/export_genai_log.py --list
```

Export one at a milestone — a finished task, or the end of a week:

```bash
uv run python scripts/export_genai_log.py --member kvb125 --topic part2-data-report
```

That writes `genai-logs/<yyyy-mm-dd>-<member>-<topic>.txt`. Useful flags:

| Flag | Effect |
| --- | --- |
| `--session <id>` | Export a specific session instead of the most recent |
| `--since` / `--until` | Restrict to an ISO timestamp range, for a milestone slice |
| `--redact 'REGEX=reason'` | Add a redaction rule; repeatable |
| `--redact-home-path` | Also redact the absolute home directory path |
| `--full` | Keep tool outputs in full instead of truncating them |

## What the exporter guarantees

Emails, GitHub/HF/AWS/API tokens are redacted by default. Every redaction,
truncation and omission leaves an inline marker with its reason and character
count, and the footer totals prompts, responses, reasoning blocks, tool calls, tool
results, redactions, truncations and every skipped bookkeeping record — so a reader
can confirm nothing vanished.

Selection is by session and time range only. There is deliberately no content
filter: a log that is shaped to give a particular impression of the work is not the
complete log the description asks for, and since all aids are permitted on this
course, an accurate log costs nothing.

Logs are committed, not gitignored, so they cannot be lost.
