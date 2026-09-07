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

## Convention

Export each session as plain text or PDF:

```
genai-logs/<yyyy-mm-dd>-<member>-<topic>.txt
```

Logs are committed, not gitignored, so they cannot be lost. Mark any redaction
inline as `[REDACTED: reason]`.
