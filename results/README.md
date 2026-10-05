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
| `part5-learned-answerability.json` | `scripts/run_learned_answerability.py` | The Part 2 baselines recomputed next to the Part 5 classifiers; the logistic regression's C grid, selected model, training-split results and strongest weights; the BiLSTM's per-seed epochs, histories, timings, mean and s.d. validation results; question-only ablations of both; the Telugu unseen-question row; agreement with the rule; the XLM-R embedding probe; the error-sample counts and rows; every validation example's probability of *unanswerable* under each model |
| `part5-error-sample.csv` | `scripts/run_learned_answerability.py` | The sampled validation errors of the better learned classifier, with every model's decision, the question, answer and context |
| `part5-error-annotations.csv` | **by inspection** | One row per sampled error: its category, an English gloss of the question, a note, and `checked_by`. The categories, glosses and notes were drafted by the agent (Claude Code, 28 Sep 2026) from reading each question, passage and gold answer. Each member adds their identifier to `checked_by` after checking a row. The error-category table is generated from this file; no script writes it |
| `part6-colab/part6-seed<S>.json` | `scripts/run_integrated_qa.py train` (Colab GPU) | One file per seed of the fine-tuned XLM-R: config, window counts, per-epoch training loss and time, and every validation example's null score and five best spans after each epoch; the selected epoch; GPU, CUDA, library versions, the commit the wheel was built from and the installed package's SHA-256 |
| `part6-integrated-qa.json` | `scripts/run_integrated_qa.py evaluate` | Each seed's threshold and epoch chosen on validation, its SQuAD-v2 and answerability report at that threshold, at threshold 0 and with cross-fitted thresholds; means and s.d.; forced spans under the Part 3 code; the Rule + labeller pipeline and the empty output; agreement with and exact McNemar tests against the Part 5 classifiers; error counts and the sampled rows; the code check |
| `part6-error-sample.csv` | `scripts/run_integrated_qa.py evaluate` | The sampled validation errors of XLM-R seed 0 at its threshold, with its prediction, the runner-up span, the rule's, BiLSTM's and labeller's outputs, the question and the passage |
| `part6-error-annotations.csv` | **by inspection** | As for Part 5: category, gloss, note and `checked_by` per sampled error; drafted by the agent, checked by both members |

Datasets, caches and model checkpoints never go here (see `.gitignore`).
