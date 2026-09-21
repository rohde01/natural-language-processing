# Results

Small, tracked JSON files written by the scripts in `scripts/`. Each carries an
`environment` block (hardware, Python and library versions, git commit, device)
from `nlpproj.repro.environment_info`, so the reproducibility appendix can be written
from these files rather than from memory.

| File | Written by | Contents |
| --- | --- | --- |
| `part2-data-report.json` | `scripts/data_report.py` | Counts, answerability, length statistics (word and XLM-R subword), duplicates, top question tokens, offset verification, validation questions seen verbatim in training |
| `part2-baselines.json` | `scripts/run_baselines.py` | Majority-class and rule-based answerability results on train and validation, per language, plus per-rule firing diagnostics |
| `part3-span-labelling.json` | `scripts/run_span_labelling.py` | BIO conversion audit; empty and anchor-overlap span baselines; the labeller's selection grid; per-seed, mean and s.d. validation results for the question-conditioned labeller and its context-only ablation (training split for reference); implied answerability; decoding and error diagnostics; learned question weights; training time and size |
| `part4-language-model-<lang>.json` | `scripts/run_language_model.py --lang <lang>` | One file per member's language (`te`, `ar`): data and vocabulary counts; the cross-validation grid and chosen order; validation perplexity and OOV rate of every model, on all distinct validation questions and on those not seen in training; diagnostics (surprisal by token category, seen vs unseen, answerable vs unanswerable rows, groups by opening and last word, extremes); every distinct validation question's per-token scores under the chosen model; timings |

Datasets, caches and model checkpoints never go here (see `.gitignore`).
