# TA feedback: Parts 2–5 checkpoint

| | |
| --- | --- |
| Submission | The Parts 2–5 report: data report, answerability baselines, span labelling, language models, learned answerability (course weeks 36–39) |
| Channel | Absalon feedback checkpoint (ungraded): a written comment |
| From | Andreas Sebastian Melbye (TA) |
| Addressed to | The group (no name) |
| Recorded here | 5 October 2026 |

## Feedback (verbatim)

> Hi,
>
> Again this is a very good report! Really good job! You answer all the questions in
> the weeks.
>
> I like your results section much more now, its a more coherent text.
>
> In table 1, please add a overall line.
>
> Please take a look at your table 5, report the token-level answer-token F1.
>
> Also report whether your tests passed or not.
>
> Again, the main 'problem' with your report is the length. Anything above 5 pages
> will not be graded, so make sure to be under the limit.
>
> Overall, this is excellent work, the underlying analysis is strong.
>
> Don't hesitate to reach out on Absalon or at andreas.melbye@di.ku.dk with any
> questions

Line breaks are ours; the wording and spelling are the TA's. No inline PDF comments
were passed on with this checkpoint.

## Points raised

1. **Table 1:** add an overall line.
2. **Table 5** (span labelling): report the token-level answer-token F1.
3. **Tests:** report whether they passed.
4. **Length**, again the main problem: content past 5 pages is not graded.

The TA also said the report answers every week's questions, and that the Results
sections now read as coherent text, which was the point of the Parts 2–4 feedback.

## Response

Addressed on the branch `ta-feedback-parts-2-5`.

1. **Table 1: done.** Each split has its overall row back (`all`: 6,335 training
   examples, 94.3% answerable; 1,155 validation, 85.8%), with pooled length medians and
   IQRs. PR #5 had cut these rows to save space and put the counts in the text. The text
   no longer repeats them. `scripts/data_report.py` renders the rows again, re-rendered
   from the recorded JSON with `--table-only`, so no numbers changed.
2. **Table 5: done.** The table had the answer-token F1 of both learned models, but the
   header said only "F1", the caption did not name the metric, and the empty output
   had no F1 column. Now:
   - the empty output has an F1 column (0.00 by definition, since it predicts no
     answer tokens);
   - the caption reads "answer-token F1 and exact match";
   - §4 defines the metric as B and I tokens positive, pooled over all contexts, and
     says how unanswerable examples enter it;
   - the Results interpret the labeller's low F1: precision 0.55 and recall 0.09,
     because it abstains on 70% of answerable questions.

   The header stays "F1": "Tok. F1" pushed the table past the column width.
3. **Tests: done.**
   - §4 now says the BIO unit tests all pass, and on which cases: an answer at
     character 0, a multi-token answer, adjacent punctuation, an unanswerable example,
     and widening.
   - It also gives the data-level check: every answer that is not widened maps back to
     its exact characters (5,900 training and 986 validation). The 77 widened spans all
     contain their answers.
   - §2's offset check now says outright that it found no failure.
   - The appendix gives the suite: 171 tests, all passing (`uv run pytest`,
     5 October 2026).
4. **Length: cut to the budget.** Title through Part 5 measures 2.99 pages without TODO
   markers, down from 3.07, and now includes the three additions above. Part 5 ends at
   the foot of page 3. That leaves 2.01 pages for Parts 6–8, limitations and the
   conclusion, against a planned 2.0 (`report/README.md`).

   What paid for it:
   - every caption was shortened, which saved a full-width line in Table 3;
   - details went to the appendix: the `<unk>` threshold's rationale and the zero-width
     characters;
   - text that repeated other parts of the report was dropped: the overall counts (now
     in Table 1), the labeller's settings selection (in the appendix), and the six
     script tokens for `when` and `how many` (five of them are in Table 2);
   - sentences across §2–§5 were tightened.

   No finding was removed. The Arabic paragraph in §5 (Mathilde's experiment) was not
   touched. The shared method paragraph of §5 and Table 6's caption, which cover her
   experiment too, were tightened: the `<unk>` rationale went to the appendix, and the
   caption no longer says that bold is "not always the lowest here", which the table
   shows (Telugu 12.3 against 12.5). Mathilde approved these changes on 5 October
   2026.

| Part | 28 Sep | 5 Oct | Budget |
| --- | --- | --- | --- |
| Title block + §1 | 0.26 | 0.26 | 0.35 |
| Part 2: §2 + §3 | 1.04 | 1.01 | 1.1 |
| Part 3: §4 | 0.60 | 0.60 | 0.55 |
| Part 4: §5 | 0.57 | 0.53 | 0.45 |
| Part 5: §3 | 0.61 | 0.60 | 0.55 |
| **Title, §1, Parts 2–5** | **3.07** | **2.99** | **3.0** |

Rows are rounded. Measured with `scripts/measure_pages.py` (`\draftfalse` and
`\raggedbottom`, each table credited to its own section). The draft PDF the TA reads, with its red TODO markers, went from 3.34
to 3.24 pages of body. As before, the TODO markers make the draft look about 0.25 page
longer than the report is.
