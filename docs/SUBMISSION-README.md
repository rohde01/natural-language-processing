# Reliable Multilingual Question Answering — Group 42

Code, challenge set and generative-AI logs for the NDAK18000U project of Carl-Emil Rohde
(kvb125) and Mathilde Gudbjørn Sanbeck (zpn710). The report is submitted separately.

| Path | Contents |
| --- | --- |
| `src/nlpproj/` | All logic: data, baselines, labeller, language models, classifiers, QA, evaluation |
| `scripts/` | One entry point per part; `validate_challenge.py` is the course's validator, unmodified |
| `tests/` | pytest suite, seconds, no GPU or network |
| `notebooks/` | Colab launchers for the two GPU runs (Parts 6 and 7) |
| `challenge.json` | The challenge set; built from `data/challenge/<member>.json` |
| `results/` | Inputs the scripts cannot recreate on a CPU: hand annotations (`*-annotations.csv`), the Colab outputs (`part6-colab/`, `part7-colab/`), the NLLB translations, and the Part 3 results the tests check |
| `genai-logs/` | Complete logs of every AI interaction |

## Setup

Requires [uv](https://docs.astral.sh/uv/). The dataset `coastalcph/tydi_xor_rc` is
downloaded from the Hugging Face Hub on first use.

```bash
uv sync
uv run pytest
```

## Reproducing the results

Run from this directory, in this order; each script writes its JSON under `results/`
(with hardware, library versions and seeds) and its table under `report/tables/`.
Times are for an Apple M1 Pro CPU.

```bash
uv run python scripts/data_report.py                               # Part 2, Tables 1-2
uv run python scripts/run_baselines.py                             # Part 2 baselines
uv run python scripts/run_span_labelling.py                        # Part 3, ~5 min
uv run python scripts/run_language_model.py --lang te --member kvb125   # Part 4, all orders
uv run python scripts/run_learned_answerability.py --device cpu    # Part 5, ~25 min
uv run python scripts/run_integrated_qa.py evaluate                # Part 6, from results/part6-colab/
uv run python scripts/run_extensions.py                            # Part 7, from results/part7-colab/
uv run python scripts/build_challenge.py                           # merge and validate the set
uv run python scripts/run_challenge.py run                         # Part 8
```

**GPU steps.** Parts 6 and 7 fine-tune XLM-R on a Colab T4, three seeds each. To redo
them, build the code bundle with `bash scripts/build_colab_bundle.sh 6` (or `7`), then
follow `notebooks/part6_colab.ipynb` or `part7_colab.ipynb`, and copy the per-seed JSON
files into `results/part6-colab/` or `results/part7-colab/`. The translations are redone
with `uv run python scripts/translate_questions.py` (minutes on Apple MPS).

**Part 8** loads the seed-0 XLM-R checkpoints saved by those runs from `checkpoints/`
(`checkpoint-seed0/` and `checkpoint-part7-translate-seed0/`). They are too large to
submit; without them, only the GPU runs above recreate them.
