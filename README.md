# NDAK18000U — group project

Multilingual extractive question answering on TyDi QA, plus a group-authored
adversarial challenge set of matched answerable/unanswerable pairs.

Course materials: [coastalcph/nlp-course](https://github.com/coastalcph/nlp-course).
The authoritative project specification lives on Absalon, not in either repository.

**Hand-in: 30 October 2026, 17:00, via Digital Exam.**

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned to match Colab.

```bash
uv sync
```

That creates `.venv` and installs everything, including dev tools. Then enable the
notebook output filter once per clone:

```bash
uv run nbstripout --install --attributes .gitattributes
```

## Layout

| Path | Contents |
| --- | --- |
| `src/nlpproj/` | All real logic — importable and testable |
| `scripts/` | Entry points and the vendored course validator |
| `data/challenge/` | One challenge-set shard per group member |
| `tests/` | pytest suite; runs in seconds, no GPU |
| `notebooks/` | Analysis and report figures only |
| `report/` | The joint report |

## Common commands

Run the tests:

```bash
uv run pytest
```

Lint and format:

```bash
uv run ruff check --fix . && uv run ruff format .
```

Build and validate the challenge set from the per-member shards:

```bash
uv run python scripts/build_challenge.py
```

Validate an existing `challenge.json` with the course validator directly:

```bash
uv run python scripts/validate_challenge.py challenge.json
```

## Hardware

Local training runs on Apple MPS (`torch.backends.mps.is_available()` is true on
this machine). That is fine for smoke tests and small runs. For a full XLM-R
fine-tune, use Colab with a GPU runtime and bring the results back here.
