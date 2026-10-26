# Part 8: challenge-set protocol, recorded before the set was written

Written on 26 October 2026 and committed before any challenge record was written and
before any system was run on one, so the git history shows that it came first. The
design was fixed in the planning session the same day. Nothing below is changed after
the run; the outcome is appended in its own section, as in `part7-predictions.md`.

The challenge set is never used for model selection, threshold tuning or prompt
development. Every model and threshold below was fixed on the training and validation
splits in Parts 2–7.

## The set

Each member writes exactly five matched pairs (ten records) in their own shard,
`data/challenge/<member>.json`; nobody edits the other's shard.

- **Languages.** kvb125 writes Telugu (`te`), zpn710 Arabic (`ar`): each member's Part 4
  language. Korean and unseen languages are left out, so the set has no zero-shot
  evaluation; that is a stated limitation.
- **Alteration types.** Both members use the same five, one pair each, recorded in an
  extra `alteration` field of both records (the course validator allows extra fields):

  | `alteration` | Answerable question | Unanswerable twin |
  | --- | --- | --- |
  | `entity` | asks about an entity the passage describes | the same question about a related entity of the same type that the passage does not describe |
  | `relation` | asks for a relation the passage states | the same entity, a relation the passage does not state (opened → closed) |
  | `ordinal` | asks for the first / largest / earliest item | the second / smallest / latest, which the passage does not give |
  | `time` | asks for a value at a time the passage gives | the same value at a time it does not give |
  | `role` | asks who did something to someone | the reverse role, which the passage does not state |

  Each type thus appears once in Telugu and once in Arabic, so a failure can be traced to
  the language or to the alteration.
- **Minimal and still sensible.** The twin differs from the answerable question in one
  word or phrase, keeps its question word, and is a natural question about the passage's
  topic.
- **Hard to abstain on.** The passage contains a span of the type the twin asks for (a
  second date, person or place), so a model that ignores the changed word finds an answer.
- **Wh-questions only.** In TyDi's Arabic and Korean the unanswerable questions are
  mostly yes/no questions, which the rule and the classifiers learn to flag. Every
  challenge question is a wh-question, so question form alone cannot separate the twins.
- **Contexts.** One paragraph of an English Wikipedia article per pair, of TyDi passage
  length (about 60–250 words), copied verbatim from a fixed revision. The `source_url`
  is that revision's permanent link (`?oldid=`). A script checks that no context occurs
  in the TyDi training or validation passages.
- **Authoring.** The agent (Claude Code) drafts the pairs; each member checks and approves
  their own shard, and the shard records it in this file's outcome section. The meaning of
  every non-English question is checked with a translation tool that is **not** one of the
  evaluated systems (never NLLB, which Extension A uses), and questions are never revised
  in response to any evaluated system's output. Neither member is a native speaker of
  Telugu or Arabic; that is a stated limitation.
- `answer_start` is derived by `nlpproj.challenge.make_pair`, never typed, and
  `scripts/build_challenge.py` must exit cleanly.

## Frozen systems

All seed 0, with the thresholds already chosen on validation. A record is *answered*
(not abstained on) unless the decision below abstains.

| System | Part | Frozen as | Abstains when |
| --- | --- | --- | --- |
| Rule | 2 | `RuleBasedAnswerability(lexical_cues=False)`, the reported rule | the question is polar |
| BiLSTM | 5 | question-conditioned BiLSTM, seed 0, retrained with the recorded settings | P(unanswerable) > 0.5 |
| Labeller | 3 | `QuestionConditionedLabeller.from_results(…, "question_conditioned", seed=0)` | it decodes the empty span |
| XLM-R | 6 | `checkpoint-seed0` (epoch 3) | d > τ = −2.6342 |
| Translate | 7A | `checkpoint-part7-translate-seed0` (epoch 3), questions translated with the Part 7 NLLB settings | d > τ = −5.6907 |
| Language τ | 7B | XLM-R's d | d > τ_ar = 0.6032 / τ_te = −5.4559 |
| Gate | 7B | XLM-R's d and the BiLSTM | d > τ = −1.1607 or P(unanswerable) > θ = 0.5424 |

d is XLM-R's null score minus its best span score, as in Part 6. The rule and the BiLSTM
decide answerability only; the other five also return a span.

**Freeze check, before the set is run.** `scripts/run_challenge.py --check-frozen`
rebuilds or loads every system and runs it on the validation split. It passes only if:
the rule and the labeller reproduce their recorded validation results exactly (labeller
seed 0 EM 0.2398); the BiLSTM's validation probabilities match the saved
`recurrent_seed0` to 1e-5; and each XLM-R checkpoint, run locally, reproduces its saved
Colab decisions on at least 99% of validation rows with SQuAD-v2 F1 within 0.005 of the
recorded value (Colab ran in fp16, so d differs slightly). The check is committed before
the shards.

## Metrics

Per system, per language (te, ar) and overall, with counts out of the number of records
or pairs:

- **A✓**: answerable records handled correctly. Span systems: answered with an exact
  match after SQuAD normalisation (token F1 is also recorded). Rule and BiLSTM: predicted
  answerable.
- **U✓**: unanswerable twins abstained on.
- **Pairs✓**: pairs with both records correct, the headline number.
- **Direction** (XLM-R, Translate; BiLSTM by its probability): pairs where the
  unanswerable twin gets the higher no-answer score, whatever the threshold. This shows
  whether the system registers the alteration even where it does not abstain. Tested
  with an exact one-sided sign test.
- **Same span** (span systems): pairs where the twin gets the same span as its answerable
  question.

Every failed pair gets one primary cause, checked in this order:

1. **Abstention**: the system abstained on the answerable question.
2. **Extraction**: it answered the answerable question with the wrong span.
3. **Alteration**: it got the answerable question right but answered the twin.

**Language** is not assigned per pair. It is judged by two contrasts on the same
alterations: Telugu against Arabic, and XLM-R against Translate, which differ only in the
question's language (exact McNemar test on pair correctness). Annotations then say, per
failed pair, whether the question's meaning plausibly reached the model. With 10 or 20
pairs, differences of one or two pairs are within noise; "significant" is used only with
a test.

## Predictions

1. **Minimal alterations are harder than TyDi's unanswerable questions.** XLM-R abstains
   on every unanswerable Arabic validation question (recall 1.00) but on at most 7 of the
   10 Arabic twins. Refuted if it abstains on 8 or more.
2. **Question form alone separates no pair.** The rule gets 0 of 20 pairs right (it
   abstains only on polar questions, and every challenge question is a wh-question). The
   BiLSTM, which on validation abstains mostly on question form, gets at most 3 of 20.
   Refuted if the rule gets any pair or the BiLSTM more than 3.
3. **XLM-R registers the alteration even where it does not abstain.** Its d is higher on
   the unanswerable twin in at least 15 of 20 pairs (one-sided sign test, p < 0.05).
   Refuted if 14 or fewer.
4. **The gate helps on pairs.** The gate gets more pairs right than XLM-R. Refuted if it
   gets the same number or fewer.
5. **Translation helps Telugu's spans.** Translate answers at least as many Telugu
   answerable questions exactly as XLM-R does, and more pairs right in Telugu. Refuted if
   it gets fewer exact answers or no more Telugu pairs.

## Amendment to the freeze check (26 October 2026, before any record was written)

The BiLSTM criterion above ("match the saved `recurrent_seed0` to 1e-5") could not be met
by any model: Part 5 saved its probabilities rounded to 4 decimals, so rounding alone
leaves differences up to 5e-5. The first freeze-check run found exactly that maximum
(5.00e-05). The criterion is replaced by a stricter one: the retrained probabilities,
rounded to 4 decimals, equal the saved ones on every validation row, and the selected
epoch equals the recorded one. Nothing else changes, and no challenge record existed when
this was written.

## Outcome (added after the run, 26 October 2026)

Everything above the amendment is unchanged since commit b11abc9. The set was committed in
f1bdb5d, after the freeze check (6e51afd). Numbers come from `results/part8-challenge.json`.

**A counting error in the predictions.** The predictions were written as if the set had 20
pairs (10 per language). It has 10 pairs, 5 per language, as the description requires
(five pairs per member). Each prediction is judged as written and scaled to 10 pairs; no
verdict depends on the reading.

1. **Held.** XLM-R abstains on 0 of the 5 Arabic twins (written: at most 7 of 10).
2. **Held.** The rule and the BiLSTM get 0 of 10 pairs right; neither abstains on any
   twin.
3. **Refuted.** XLM-R's d is higher on the twin in 7 of 10 pairs (written: at least 15 of
   20; scaled: at least 8 of 10); one-sided sign test p = 0.17.
4. **Refuted.** The gate gets 0 pairs, as does XLM-R: the BiLSTM's probability never
   exceeds θ = 0.54 on a twin.
5. **Refuted.** Translate answers 2 of 5 Telugu questions exactly, as XLM-R does (that half
   held), but gets no more Telugu pairs (0 and 0).

No system gets a pair right. Every system that can answer answers all 10 twins, and XLM-R
gives the twin the same span as its answerable question in 9 of 10 pairs; its largest d
on the set is −3.39, below τ = −2.63. NLLB keeps the alteration in all 10 translated
twins, so the failure is not the language. Per-pair notes are in
`results/part8-pair-annotations.csv`.
