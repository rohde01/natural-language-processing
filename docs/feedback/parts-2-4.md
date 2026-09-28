# TA feedback: Parts 2–4 checkpoint

| | |
| --- | --- |
| Submission | The Parts 2–4 report as merged in PR #5: data report, answerability baselines, span labelling, language models (course weeks 36–38) |
| Channel | Absalon feedback checkpoint (ungraded): a written comment and three inline comments on the PDF |
| From | Andreas Sebastian Melbye (TA) |
| Addressed to | The group (no name) |
| Recorded here | 28 September 2026 |

## Feedback (verbatim)

> Hi,
>
> Very strong report, the metrics are correct, well-specified as in Section 1, and you
> answer the questions in the weeks.
>
> My main note is about the writing style in the Results paragraphs (Sections 3–5
> especially). Right now it reads as a sequence of individual statistics stated
> back-to-back, without much connective tissue between them, each sentence reports a
> number, but it's often not clear which number is the point and which is supporting
> detail, or how one sentence's finding leads to the next. For example, in Section 4:
>
> "The EM of the empty output equals the share of unanswerable questions. Without
> question features the labeller abstains on 97% of questions, and its forced spans are
> exact for only 12% of answerable ones. With the question, token F1 rises to 0.15 (P
> 0.55, R 0.09), EM to 0.23 and forced EM to 0.22."
>
> Each of these is a real, useful finding, but stacked like this they read as a list of
> facts rather than an argument. Try leading each paragraph with the takeaway in plain
> language, then use the numbers to support it. An also, we can read the numbers in the
> tables, its more interesting to use your limited number of pages on discussions about
> why this is happening. I'd go through Sections 3–5 with this in mind, because you
> clearly understand why your numbers look the way they do, as your hypotheses are good
> and  insightful, so the fix is mostly about surfacing that understanding in full
> sentences before the numbers, rather than making the reader reconstruct it themselves.
>
> Otherwise this is excellent work, the underlying analysis is strong.
>
> Don't hesitate to reach out on Absalon or at andreas.melbye@di.ku.dk with any
> questions

Line breaks are ours; the wording and spelling are the TA's.

### Inline comments (verbatim)

| Anchored at | Comment |
| --- | --- |
| End of the §4 Results ("…a macro-F1 of only 0.37, below the majority class.") | This section is a bit chaotic with a lot of numbers, and the text seems to be a bit incoherent |
| First sentence of §5 ("Each of us trained an n-gram model on one language's training questions:") | Note that you have to do this on the same language, with two different language models |
| Table 5, the bold 15.7 | What does bold text indicate? |

## Points raised

1. **Results style, §3–§5.** The Results paragraphs read as statistics stated back to
   back. Lead each paragraph with its takeaway in plain language and use the numbers as
   support. The tables already give the numbers, so spend the pages on why the results
   look as they do.
2. **§4 in particular** is "a bit chaotic with a lot of numbers" and "a bit incoherent".
3. **§5: "the same language, with two different language models".**
4. **Table 5:** what bold indicates.

The TA also said the metrics are correct and well specified (Section 1), that the report
answers each week's questions, and that the hypotheses are good.

## Response

Addressed on the branch `ta-feedback-parts-2-4`.

1. **Results style: done.** Each Results paragraph in §3–§5 now opens with its finding,
   followed by the reason and then only the numbers that support it. Numbers that the
   tables already show are no longer repeated in the text.
   - §3: the rule works for Arabic and Korean because there unanswerability shows in the
     form of the question. Its errors are questions whose label ignores their form. It
     cannot work for Telugu, whose unanswerable questions are ordinary wh-questions. The
     majority class's 86% accuracy is explained, not just reported.
   - §4: two claims, each with its reason. First, the question tells the labeller what
     kind of answer to look for, but not which one, because question and passage share
     no words. Second, its empty outputs signal uncertainty, not a missing answer, and
     that costs half its exact answers.
   - §5: one shared finding comes first: both models find the shape of a question
     easier than its words. Then each member's hypothesis is stated first, followed by
     its evidence and mechanism.
2. **§4: rewritten along those two claims.** The quoted sentence about the empty
   output's EM moved into the metric definition. There it explains how unanswerable
   examples enter EM, which Section 1 of the description requires. "Forced span" is now
   defined before it is used. The Results no longer repeat token F1, EM or P/R from
   Table 4. The ungrammatical sentence "whatever answer text they keep and no subword
   pieces are involved" is fixed.
3. **§5: clarified; the design is unchanged.** The description (§4, p. 4) asks for
   "one language-model experiment on questions in one of Arabic, Korean or Telugu; use
   different languages within a group whenever possible". It also says "otherwise
   compare models only within the same language and representation". We read the TA's
   comment as the second rule.

   Each experiment already compared several models on one language, over the same tokens
   and vocabulary: uniform, unigram, and Kneser–Ney of order 2–4. The text did not say
   so, and Table 5 puts both languages in the same columns. §5 now opens by saying so,
   and by saying that no perplexities are compared across languages.

   **Decided (28 September 2026):** we take the most plausible reading, the
   description's within-language rule, and keep the design. Requiring both members to
   work on one language would contradict "use different languages within a group
   whenever possible". We have not asked the TA. If a later checkpoint repeats the
   point, we will ask on Absalon.
4. **Table 5: done.** The caption now says that bold marks the order chosen by
   cross-validation on the training questions. That is not always the lowest validation
   perplexity: Telugu's 4-gram scores 12.3 against the trigram's 12.5. The caption also
   explains the "unseen" row.

**Length.** Explaining instead of listing did not come free. Measured with `\draftfalse`
and `\raggedbottom`, each table credited to its own section:

| Part | Before | After | Budget |
| --- | --- | --- | --- |
| Title block + §1 | 0.26 | 0.26 | 0.35 |
| Part 2: §2 + §3 | 1.05 | 1.06 | 1.1 |
| Part 3: §4 | 0.58 | 0.60 | 0.55 |
| Part 4: §5 | 0.52 | 0.57 | 0.45 |
| **Title, §1, Parts 2–4** | **2.40** | **2.48** | **2.45** |

Most of the growth is in §5: the bold and "unseen" explanations in the Table 5 caption,
and the sentences stating the within-language comparison. Those answer comments 3 and 4
directly. The draft PDF with TODO markers, as the TA reads it, went from 2.70 to 2.78
pages of body.

The Arabic paragraph in §5 is Mathilde's experiment. Its wording changed and three
supporting numbers were dropped: the second spelling pair (26.5 against 13.5), polar
questions' 18.2 against 15.3, and the 2.7 of the low-perplexity example. None of its
findings changed. It needed her review before merge. PR #7 was merged first, and
Mathilde reviewed and approved the paragraph on 28 September 2026.
