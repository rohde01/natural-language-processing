# NDAK18000U — group project

**Reliable Multilingual Question Answering.** How reliably can a multilingual QA
system extract an answer from an English context and abstain when that context does
not support an answer?

Questions in **Arabic (ar), Korean (ko) and Telugu (te)**; contexts and answer spans
in English. Dataset: [`coastalcph/tydi_xor_rc`](https://huggingface.co/datasets/coastalcph/tydi_xor_rc)
— a combined, simplified reading-comprehension variant of XOR QA and XOR-AttriQA.

Full spec: [`docs/project-description.pdf`](docs/project-description.pdf). It wins
over anything written here.

**Hand-in: 30 October 2026, 17:00 Copenhagen time, on Digital Exam.**
Ungraded feedback checkpoints every Monday in weeks 36–41 on Absalon.

## Stages

| Part | Week | Deliverable |
| --- | --- | --- |
| 2 | 36 | Data report + majority-class and rule-based answerability baselines |
| 3 | 37 | Character offsets → BIO labels; one question-conditioned sequence labeller |
| 4 | 38 | One language-model experiment **per member**, on different languages |
| 5 | 39 | Learned answerability: interpretable baseline + recurrent classifier |
| 6 | 40–41 | Integrated multilingual Transformer QA with a tuned no-answer threshold |
| 7 | 43 | One distinct extension **per member** |
| 8 | 43–44 | Paired challenge set: exactly 5 pairs / 10 records **per member** |

The report is organised as a coherent investigation, **not** one section per week.

## Shared evaluation protocol

Fit on train, select on validation. Report overall **and** per language, always with
the number of examples evaluated.

- **Answerability** — macro-averaged F1, plus precision/recall/F1 for both classes.
  Accuracy alone is insufficient; the classes are imbalanced.
- **BIO span labelling** — token-level answer-token F1 (B and I positive, O negative)
  and exact span match. State how unanswerable examples enter each metric.
- **Integrated QA** — SQuAD-v2 exact match and token F1, plus answerability macro-F1
  at the chosen no-answer threshold.

Same splits and same evaluation code for anything being compared. At least one
simple interpretable baseline per learned task. More than one seed where stochastic
variation could change a conclusion.

**The challenge set is never used for model selection or prompt development.**

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12, pinned to match Colab.

```bash
uv sync
```

Then, once per clone (git filters are not carried in the repo):

```bash
uv run nbstripout --install --attributes .gitattributes
```

## Layout

| Path | Contents |
| --- | --- |
| `src/nlpproj/` | All real logic — importable and testable |
| `scripts/` | Entry points and the vendored course validator |
| `data/challenge/` | One challenge-set shard per member |
| `tests/` | pytest suite; seconds, no GPU |
| `notebooks/` | Analysis and report figures only |
| `report/` | The joint report (ACL template, 5 pages for a pair); `main.pdf` is tracked |
| `genai-logs/` | Required AI interaction logs — a graded deliverable |
| `CONTRIBUTIONS.md` | Contribution log — **untracked**, see below |
| `docs/` | The project description PDF |

## Commands

```bash
uv run pytest
```

```bash
uv run ruff check --fix . && uv run ruff format .
```

```bash
uv run python scripts/build_challenge.py
```

Rebuild the report and commit the PDF (`report/main.pdf` is tracked and must stay
current):

```bash
./scripts/build_report.sh
```

Export a generative-AI interaction log at a milestone:

```bash
uv run python scripts/export_genai_log.py --member kvb125 --topic part2-data-report
```

## Contribution log

`CONTRIBUTIONS.md` is deliberately untracked. It is always populated by both group
members together, in person, on the main machine (kvb125's) — so it is never merged
between clones and never edited by one member alone. The report's contribution statement is written
from it.

Because it is untracked, it exists in exactly one place. Do not rely on git to back
it up.

## Reproducibility

Reproducibility is 10% of the grade. For **every** learned model, record hardware,
software versions, random seeds, training time and number of training examples.

The two clones do not run on the same hardware, so "local" means something different
per member. Always record which machine produced a result.

| Member | Machine | Local accelerator |
| --- | --- | --- |
| kvb125 | macOS | Apple MPS |
| zpn710 | Windows 11 | none — CPU only (AMD integrated GPU; no CUDA, no MPS) |

Neither machine has CUDA. Write device selection as `mps → cuda → cpu`, never
hardcoded, so the same code runs on both clones and on a Colab GPU.

MPS is fine for smoke tests. On the CPU-only clone, keep local runs to small samples
and treat timings as indicative only. Full fine-tuning belongs on a Colab GPU runtime
for **both** members, with results and recorded settings brought back here.
