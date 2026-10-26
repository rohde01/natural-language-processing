# Part 7: hypotheses recorded before the extensions were run

Written on 26 October 2026, before any extension had been run or any of its numbers
computed, and committed before the runs, so the git history shows that they came first.
The design was fixed in the planning session the same morning.

Both extensions are compared with the Part 6 XLM-R model (§6) on the same 1,155
validation rows, under the same SQuAD-v2 and answerability code. **Every number below is
cross-fitted**: thresholds are chosen on one of the two folds of validation questions used
in Part 6 (`CROSS_FIT_FOLDS = 2`, `CROSS_FIT_SEED = 0`, grouped by question) and scored on
the other. A method with three thresholds is otherwise flattered against one with a single
threshold. All values are means of seeds 0–2. The core model's cross-fitted references,
from `results/part6-integrated-qa.json` (`xlmr.cross_fitted_mean`):

| | ar | ko | te | unseen te | all |
| --- | --- | --- | --- | --- | --- |
| SQuAD-v2 F1 | 0.632 | 0.643 | 0.517 | 0.581 | **0.597** |
| Answerability macro-F1 | 0.878 | 0.789 | 0.619 | 0.521 | 0.759 |

Each prediction names its metric, its expected direction and the result that would
refute it. Per-seed differences are reported as well, but the prediction is about the
mean.

## Extension A — translate the question (kvb125, Carl-Emil)

**Design.** Every Arabic, Korean and Telugu question (training and validation) is
translated into English with `facebook/nllb-200-distilled-600M` (the model of Lab 7):
beam search with 4 beams, at most 64 new tokens, each distinct question once. Then
XLM-R is fine-tuned exactly as in Part 6 (same checkpoint, windowing, optimiser, epochs,
seeds 0–2, Colab T4 with fp16), with the translated question in place of the original.
Only the question text differs. The threshold and epoch are chosen as in Part 6.

**Why.** In Part 6 the question and the passage share no words, so the model must match
them across languages. A translated question shares words with the passage again,
including the words the passage lacks when the question is unanswerable. Machine
translation can also garble names, which are often transliterated in Telugu.

1. **Extraction and answering overall.** SQuAD-v2 F1 over all languages is higher than
   the core's 0.597. Refuted if it is at most 0.597.
2. **Abstention in Telugu.** Telugu's unanswerable questions are ordinary wh-questions
   whose answer the passage lacks, which lexical overlap can expose. Telugu macro-F1 is
   higher than the core's 0.619, and on the Telugu rows with an unseen question higher
   than 0.521. Refuted if either is not higher.
3. **No abstention gain in Arabic and Korean.** There, unanswerable means a yes/no
   question, whose form survives translation, and the core already catches nearly all of
   them. Macro-F1 rises by at most 0.03 in each (core 0.878, 0.789). Refuted if either
   rises by more than 0.03.

## Extension B — alternative no-answer decisions (zpn710, Mathilde)

**Design.** No new model is trained. The decisions are recomputed from the saved outputs
of the core model (`results/part6-colab/`, the selected epoch of each seed) and the Part 5
BiLSTM's validation probabilities of *unanswerable* (`recurrent_seed<S>`, paired by
seed). Only thresholds are chosen on validation, as the protocol allows; nothing is
fitted there beyond them. Each threshold maximises SQuAD-v2 F1, as in Part 6.

- **B1, per-language thresholds:** one $\tau$ per language instead of one for all.
- **B2, BiLSTM gate:** abstain if $d > \tau$ *or* the BiLSTM's probability of
  unanswerable exceeds $\theta$; $(\tau, \theta)$ are chosen jointly over all languages.
  Otherwise the answer is XLM-R's best span. Without a gate ($\theta = 1$) this is the
  core decision.

**Why.** Part 6 found XLM-R abstaining worse than the BiLSTM. Two causes are possible: one
threshold serves three languages whose scores differ (the tuned $\tau$ suits Arabic and
Korean, while Telugu needs a lower bar), or the model lacks evidence the classifier has.
B1 tests the first, B2 the second.

4. **B1 helps, mostly in Telugu.** SQuAD-v2 F1 over all languages is higher than the
   core's 0.597, and Telugu gains more F1 than Arabic or Korean. Refuted if the overall F1
   is at most 0.597, or if Telugu's gain is not the largest.
5. **B2 helps more.** SQuAD-v2 F1 over all languages is higher than B1's, and
   answerability macro-F1 over all languages is at least 0.84. Refuted if F1 is not
   higher than B1's, or if macro-F1 is below 0.84.

For Part 8, both are frozen with seed 0: Extension A's checkpoint at its $\tau$, and
Extension B's thresholds chosen on the whole validation split.

## Outcome (added after the runs, 26 October 2026)

Everything above this section is unchanged since commit d9d108e, which predates both
extensions. The numbers come from `results/part7-extensions.json` (cross-fitted, means of
seeds 0–2; per-seed differences from the core model in brackets).

1. **Held.** Translated questions give SQuAD-v2 F1 0.621 against 0.597 (+0.032, +0.033,
   +0.006). The gain is in the spans: F1 on answerable questions rises from 0.601 to 0.626,
   most in Telugu (0.595 to 0.645).
2. **Refuted.** Telugu macro-F1 rises from 0.619 to 0.662, but on the Telugu rows with an
   unseen question it falls from 0.521 to 0.513 (+0.050, −0.094, +0.022): the model still
   abstains on only 6% of those unanswerable rows.
3. **Held, but not as reasoned.** Neither language gains: Arabic macro-F1 falls from
   0.878 to 0.861 and Korean from 0.789 to 0.736. The translated model abstains more often
   on answerable Korean questions (9% against 6%), which the 19 unanswerable ones cannot
   absorb.
4. **Held.** Per-language thresholds give F1 0.606 (+0.012, +0.016, −0.002), and Telugu
   gains most (+0.016 against +0.007 and +0.003). The gain is not stable across seeds, and
   on unseen Telugu questions F1 falls in every seed.
5. **Held.** The BiLSTM gate gives F1 0.629 (+0.034, +0.033, +0.029), above per-language
   thresholds, and macro-F1 0.863.
