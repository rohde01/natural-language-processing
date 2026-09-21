# TA feedback: Parts 2–3 checkpoint

| | |
| --- | --- |
| Submission | The combined Parts 2+3 report: data report, answerability baselines, span labelling (project weeks 1–2, course weeks 36–37) |
| Channel | Absalon feedback checkpoint (ungraded) |
| From | Andreas (TA) |
| Addressed to | Mathilde (zpn710) |
| Recorded here | 21 September 2026 |

## Feedback (verbatim)

> Hi Mathilde
>
> Very good report so far, I like your argumentation and observations a lot! Good job.
>
> Consider presenting your results right after the method description instead of
> collecting it all in the end, I think its a bit confusing, especially when you will
> add the parts from the other weeks.
>
> Please provide the results about the most common tokens in a table instead.
>
> Also, note that you are only allowed to submit 5 pages including tables, and you are
> already on almost 3 pages. Each week should be less that one page in order to fit
> everything, so start considering which parts to drop.
>
> But overall a really good report, quite clear and with some good arguments.
>
> Don't hesitate to contact us if you need help for anything.
>
> Regards
> Andreas

Line breaks are ours; the wording and spelling are the TA's.

## Points raised

1. **Structure.** Present each method's results right after its description instead of
   collecting all results at the end.
2. **Question tokens.** Give the most common question tokens as a table instead of an
   inline list.
3. **Length.** Five pages including tables, and the report is already at almost three.
   Each week should take less than one page, so start considering which parts to drop.

## Response

Addressed on the branch `ta-feedback-parts-2-3`.

1. **Structure: done.** Sections 3–6 are organised by task: answerability, span
   labelling, language modelling, integrated QA. Each section gives its method and then
   its validation results under a run-in **Results.** heading. Part 5 goes into the
   answerability section and extends its table, so its results will also sit next to
   its method. Each table is at the top of its section's source file, so it floats next
   to its results. See "Structure" in `report/README.md`.
2. **Question tokens: done.** Table 2 gives the five most frequent training question
   tokens per language, with English gloss and count. The three languages sit side by
   side in one column. It replaces the inline list, and the body did not get longer.
3. **Length: measured; the decision is deferred.** A draft build of the report as it
   stood before these changes is 2.75 pages, the TA's "almost 3". About 0.45 page of
   that is red TODO placeholders for later parts. Without them, the body is now 2.32
   pages:
   - title block and introduction: 0.26
   - Part 2: 1.24 (data 0.67, answerability baselines 0.57)
   - Part 3: 0.70
   - headings of the sections still to be written: 0.12

   Part 2 is over the TA's rule of thumb of under one page per week. Parts 2 and 3
   together are 0.29 page over their share of the budget in `report/README.md`. Which
   parts to drop will be decided once Part 4 is in.

   **Update, 21 September (Part 4 PR, branch `part4-language-models`): cuts made.**
   Part 2 is down from 1.24 to 1.05 pages and Part 3 from 0.70 to 0.58, measured without
   TODO markers. That made room for Part 4 (0.52), and the draft PDF is still 2.71
   pages. Table 3 is now one column, Table 1 lost its overall rows, the rule's word
   lists and the labeller's features moved to the appendix, and four side results were
   dropped. The TODO placeholders are one line each. Details are in `report/README.md`,
   "Page budget". Part 2 remains just over one page because the Data section frames the
   whole report.
