# Part 6: predictions recorded before the GPU run

Written on 5 October 2026, before any fine-tuned XLM-R model existed, and committed
before the Colab run, so the git history shows that they came first. The design itself
was fixed in the planning session that morning. Each prediction names its metric and
the value that would refute it. All refer to the validation split, the mean of seeds
0–2, and the threshold chosen on validation as in §6.

1. **Extraction.** Under the Part 3 word-level code, XLM-R's best non-empty span matches
   the gold span on more than 0.44 of answerable rows, twice the labeller's 0.22 (Table
   5, forced span, mean of 3 seeds). Refuted if it is at most 0.44.
   *Why:* the labeller sees only hashed question-token × context-class conjunctions.
   XLM-R reads the question and the passage jointly, in a space pretrained on all three
   languages.
2. **Abstention on Arabic and Korean.** XLM-R's answerability macro-F1 is at least 0.90
   on both (the polar rule: 0.96 and 0.91). Refuted if either is below 0.90.
   *Why:* there, unanswerable means a yes/no question, which the question's form
   signals, and the model sees the whole question.
3. **Abstention on unseen Telugu questions.** On the Telugu rows whose question does not
   occur in training, XLM-R's macro-F1 is no higher than the BiLSTM's 0.79. Refuted if
   it is higher.
   *Why:* every one of the 45 unanswerable Telugu training rows has a question that recurs
   in validation, so the training data rewards memorising those questions. Nothing in
   it teaches the model what an unanswerable unseen question looks like.
