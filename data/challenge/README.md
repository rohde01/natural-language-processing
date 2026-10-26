# Challenge-set shards

One JSON file per group member, named after the value used in that member's
`created_by` field:

| Shard | `created_by` |
| --- | --- |
| `kvb125.json` | `kvb125` |
| `zpn710.json` | `zpn710` |

Each holds exactly 10 records (5 pairs): Telugu questions in `kvb125.json`, Arabic in
`zpn710.json`, each member's Part 4 language. The design is fixed in
`docs/part8-predictions.md`, committed before any record was written.

**Provenance.** The pairs were drafted by the agent (Claude Code, 26 Oct 2026) from fixed
Wikipedia revisions: each context is one paragraph of the revision's plain-text extract
(Wikipedia API, `prop=extracts&explaintext`), and `source_url` is that revision's
permanent link. Each member checked their own shard on 26 Oct 2026: the meaning of every
question through Google Translate (not NLLB, which Extension A uses), the answer, and that
the twin is sensible but unanswerable from the passage. Both approved. No system had been
run on any record when the shards were committed.

**Alteration.** Both records of a pair carry an extra `alteration` field (the course
validator allows extra fields): `entity`, `relation`, `ordinal`, `time` or `role`, one pair
of each per member. See the table in `docs/part8-predictions.md`.

**Contexts.** `uv run python scripts/run_challenge.py contexts` checks that every context
has 60-250 words and shares no run of 12 words with a TyDi training or validation passage.

Each file is a JSON array of records. **Never edit another member's shard** — this
split is the reason we do not get merge conflicts on the challenge set.

Build the merged `challenge.json` from all shards:

```bash
uv run python scripts/build_challenge.py
```

The build refuses to write `challenge.json` unless the merged set passes the
vendored course validator, so a successful build means the set is submittable.

## Authoring records

Use `nlpproj.challenge.make_pair` rather than writing `answer_start` by hand. The
validator rejects any record where `context[start:start + len(answer)] != answer`,
and hand-counted offsets get that wrong constantly — especially with non-ASCII text.

```python
from nlpproj.challenge import make_pair

pair = make_pair(
    pair_id="oresund-bridge",
    created_by="kvb125",
    context="The Øresund Bridge opened on 1 July 2000 and connects Copenhagen with Malmö.",
    lang="da",
    source_url="https://en.wikipedia.org/wiki/%C3%98resund_Bridge",
    answerable_question="Hvornår åbnede Øresundsbroen?",
    answer="1 July 2000",
    unanswerable_question="Hvornår lukkede Øresundsbroen?",
)
```

## Schema rules the validator enforces

- Required fields: `id`, `pair_id`, `created_by`, `question`, `context`, `lang`,
  `answerable`, `answer_start`, `answer`, `source_url`
- `id` unique across the whole set
- Exactly 2 records per `pair_id`, one answerable and one not
- Both records in a pair share identical `context`, `lang`, `created_by`, `source_url`
- Answerable: non-empty `answer`, and `answer_start` indexes it exactly in `context`
- Unanswerable: `answer_start` must be `-1` and `answer` must be `""`
- `source_url` must start with `http://` or `https://`
- Same number of records per `created_by` value

## Counts (confirmed against the project description)

Part 8 requires **exactly five matched pairs — ten records — per member**. For our
group of two that is 10 pairs / 20 records, which is the validator's default
`--expected-per-member 10`. No flag needed.

Questions may be in Arabic, Korean, Telugu **or another language**; an unseen
language counts as zero-shot evaluation and must be discussed in the report.
Contexts are English. Use a public source and record its URL.

The alteration that makes the unanswerable twin unanswerable should make abstention
*difficult* without making the question nonsensical.

**Invalid records are not graded**, so `scripts/build_challenge.py` must exit clean
before submission.

**Never use the challenge set for model selection or prompt development.** All models
and thresholds are frozen before it is run.
