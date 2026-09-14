# Results

Small, tracked JSON files written by the scripts in `scripts/`. Each carries an
`environment` block (hardware, Python and library versions, git commit, device)
from `nlpproj.repro.environment_info`, so the reproducibility appendix can be written
from these files rather than from memory.

| File | Written by | Contents |
| --- | --- | --- |
| `part2-data-report.json` | `scripts/data_report.py` | Counts, answerability, length statistics (word and XLM-R subword), duplicates, top question tokens, offset verification |
| `part2-baselines.json` | `scripts/run_baselines.py` | Majority-class and rule-based answerability results on train and validation, per language, plus per-rule firing diagnostics |
| `part3-span-labelling.json` | `scripts/run_span_labelling.py` | BIO conversion audit; empty and anchor-overlap span baselines; the labeller's selection grid; per-seed, mean and s.d. validation results for the question-conditioned labeller and its context-only ablation (training split for reference); implied answerability; decoding and error diagnostics; learned question weights; training time and size |

Datasets, caches and model checkpoints never go here (see `.gitignore`).
