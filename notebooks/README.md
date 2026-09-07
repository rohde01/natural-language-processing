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
