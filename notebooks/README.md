# Notebooks

We develop locally. Notebooks here are for analysis and report figures, not for the
main pipeline — that lives in `src/nlpproj/` where it can be imported and tested.

Notebook outputs are stripped on commit by `nbstripout` (see `.gitattributes`), so
committed notebooks stay diffable and do not carry megabytes of base64 output.

Run JupyterLab against the project environment:

```bash
uv run jupyter lab
```

## Taking code to Colab for TA help

For ad-hoc TA support, upload only the code in question rather than the repo. Put
this cell at the top of the scratch notebook so the TA's runtime matches ours:

```python
%pip install -q "transformers>=5,<6" "datasets>=4,<5" "evaluate>=0.4,<1" "accelerate>=1,<2"
```

These bounds are the same ones the course labs use and the same ones pinned in
`pyproject.toml`, so code that runs locally runs there unchanged.

Then upload the module(s) you need via the Colab file browser (or
`google.colab.files.upload()`) and import them normally. Do not paste the repo URL:
the repository is private, and a Colab clone would need a personal access token.

Anything a TA suggests goes back into `src/` as a normal edit, reviewed through a
pull request like any other change. Do not let the Colab copy become the source of
truth.

## The Part 6 GPU run

Fine-tuning XLM-R (Part 6) is the one step that needs a GPU, so it runs on Colab from
`part6_colab.ipynb`. The code still comes from this repository: it travels as a wheel
built from a commit, never as a clone. Build the upload folder locally from a clean
working tree:

```bash
bash scripts/build_colab_bundle.sh
```

This writes `dist/colab-part6/` with the wheel, `run_integrated_qa.py` and
`BUILD_COMMIT`. Upload those three files and the notebook to Colab and run it. Each
seed's results file records that commit and a SHA-256 of the installed package
(`nlpproj.repro.package_digest`). `scripts/run_integrated_qa.py evaluate` checks the
digest against the commit's sources. Copy the downloaded `part6-seed<S>.json` files to
`results/part6-colab/`. The models stay on Drive.

## The Part 7 GPU run

Extension A (questions translated into English) repeats the Part 6 training on the
translated questions, from `part7_colab.ipynb`. Translate first, locally
(`uv run python scripts/translate_questions.py`, which writes
`results/part7-translations.json`), commit, then build the upload folder:

```bash
bash scripts/build_colab_bundle.sh 7
```

This writes `dist/colab-part7/` with the wheel, `run_integrated_qa.py`,
`part7-translations.json` and `BUILD_COMMIT`. Each seed's results file also records the
SHA-256 of the translations it was trained on, which `scripts/run_extensions.py` checks
against the local file. Copy the downloaded `part7-translate-seed<S>.json` files to
`results/part7-colab/`. Seed 0's model stays on Drive for Part 8.
