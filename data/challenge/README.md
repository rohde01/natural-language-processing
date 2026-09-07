# Challenge-set shards

One JSON file per group member, named after the value used in that member's
`created_by` field:

```
data/challenge/<member>.json
```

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
    created_by="<member>",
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

The count per member defaults to 10 (5 pairs). **Confirm the real number against the
Absalon assignment** before authoring in bulk — the default in the validator is a
default, not the requirement.
