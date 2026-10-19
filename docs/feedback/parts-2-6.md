# TA feedback: Parts 2–6 checkpoint

| | |
| --- | --- |
| Submission | The Parts 2–6 report: adds integrated QA with XLM-R (course weeks 40–41) |
| Channel | Absalon feedback checkpoint (ungraded): a written comment and two inline PDF comments |
| From | Andreas Sebastian Melbye (TA) |
| Addressed to | The group (no name) |
| Recorded here | 19 October 2026 |

## Feedback (verbatim)

> Hi,
>
> Really good report. You have substantially cut down the length of your report but you
> still have everything included, very good job!
>
> For week 40, as I read your report, τ is tuned on validation for SQuAD-v2 F1 (not
> macro-F1), while the LR and BiLSTM use a fixed 0.5. So, as I see it, the statement that
> XLM-R "abstains worse" is therefore partly a tuning gap in either direction. Please
> verify this.
>
> Again, as I read your report it seems that the text gives 46% exact on answerables
> "under the Part 3 code", while Table 7 implies about 50% under SQuAD-v2 scoring.
>
> Overall, this is excellent work, the underlying analysis is strong. Make sure to be
> below 5 pages when you hand in, but you have done a good job on this.

Inline PDF comments, both in §6:

> There is something with your counting here, you have 9 errors in each, but only
> describe where 8 of them comes from

(on the Errors paragraph)

> The results seems to differ a bit

(on "46% … under the Part 3 code")

Line breaks are ours; the wording and spelling are the TA's.

## Points raised

1. **τ tuning:** XLM-R's τ maximises SQuAD-v2 F1, the Part 5 classifiers use a fixed
   0.5, so "abstains worse" may partly be a tuning gap. Verify.
2. **46% vs 50%:** the text's exact-match rate on answerable questions disagrees with
   what Table 7 implies.
3. **Error counts:** false abstentions and inexact spans each have nine errors, but the
   text accounts for eight.
4. **Length:** stay under 5 pages.

## Response

Addressed on the branch `ta-feedback-parts-2-6`.

1. **τ tuning: verified. Part of the per-language gap is tuning, but not the overall
   conclusion.** The TA reads the protocol correctly: `run_integrated_qa.py` picks τ for
   SQuAD-v2 F1 and `run_learned_answerability.py` decides at 0.5. `evaluate` now also
   tunes every model's threshold for validation macro-F1, cross-fitted on the same two
   folds of questions as the existing F1 check, so no model is tuned on the rows it is
   scored on (`cross_fitted_abstentions` in `nlpproj.evaluation`, with tests).
   Macro-F1, means of 3 seeds where there are seeds:

   | | Arabic | Korean | Telugu | unseen te | all |
   | --- | --- | --- | --- | --- | --- |
   | XLM-R, τ for F1 (Table 7) | 0.89 | 0.80 | 0.64 | 0.54 | 0.78 |
   | XLM-R, τ for macro-F1 | 0.91 | 0.85 | 0.60 | 0.51 | 0.78 |
   | Logistic regression, 0.5 | 0.96 | 0.66 | 0.77 | 0.47 | 0.84 |
   | Logistic regression, tuned | 0.96 | 0.63 | 0.77 | 0.48 | 0.84 |
   | BiLSTM, 0.5 | 0.96 | 0.70 | 0.83 | 0.79 | 0.87 |
   | BiLSTM, tuned | 0.96 | 0.68 | 0.82 | 0.74 | 0.87 |

   - The F1-tuned τ makes XLM-R abstain too eagerly in Arabic and Korean; tuned for
     macro-F1 it gains 0.02 and 0.05 there, and in Korean it beats both classifiers
     (it already did at the F1 τ, which the old text did not say).
   - Overall nothing changes: 0.78 against 0.84 and 0.87.
   - McNemar tests on the macro-F1-tuned decisions: the BiLSTM is right more often than
     XLM-R in every seed (p ≤ 0.0012; was p ≤ 0.0003 at the F1 τ), the logistic
     regression in seeds 0 and 2 (p = 0.027, 0.014; seed 1 p = 0.16). Same "two of three"
     as before.

   §6 now says this; the McNemar sentence reports the fair, macro-F1-tuned comparison.
   The appendix describes the procedure.
2. **46% vs 50%: both right, different scoring.** 46% is the forced span under the
   Part 3 code (exact word span), which is what makes it comparable with the labeller's
   22%. SQuAD-v2 EM normalises case, punctuation and articles: the same forced spans score
   0.50 (0.501, 0.486, 0.520 per seed), and abstention at τ costs only 0.005 of that,
   giving Table 7's EM_a of 0.497. §6 now gives both figures and says why they differ.
   `evaluate` records the SQuAD-scored forced spans (`forced_span_squad_em_ans`).
3. **Error counts: fixed.** The two missing errors were in
   `results/part6-error-annotations.csv` and in the generated per-language table, but
   not in the text: a false abstention whose question asks for a year the passage lacks
   (row 220, Kerala's literacy rate in 2018, Telugu), and an inexact span on an ambiguous
   question (row 676, "what does HTTP mean?", Arabic). The two false answers outside the
   main category (a debatable label, a missed yes/no form) are now named too, so every
   one of the 23 errors is accounted for.
4. **Length.** The additions cost about 0.12 page; tightening §6 and moving the
   cross-fitted F1 figure (0.602 → 0.597) to the appendix won back most of it. §6 is
   0.74 page, against 0.71 before and a 0.7 budget. Body end without TODO markers:
   3.82 pages (was 3.79). See `report/README.md`.

### Also found

- **The pipeline baseline does not reproduce bit-for-bit across platforms.** On
  Windows (x86 CPU) the retrained Part 3 labeller gets EM 0.2416, 0.2242, 0.2225
  against the recorded 0.2398, 0.2268, 0.2182 (Apple M1 Pro), so `evaluate` stops at
  its reproduction check. The check was not relaxed. The pipeline columns of Table 7
  would move by at most 0.01; XLM-R's columns and the error table are identical. The
  appendix now says on which machine the labeller reproduces.
- **`results/part6-integrated-qa.json` is not regenerated on this branch** for the same
  reason. The new numbers above come from the committed code, run with only the
  labeller check bypassed, writing to a scratch directory. Rerun
  `uv run python scripts/run_integrated_qa.py evaluate` on the Mac and commit the JSON;
  Table 7 should come out unchanged.
