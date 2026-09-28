"""The Part 5 BiLSTM: batching, conditioning, padding and determinism, on toy embeddings.

No test downloads or reads XLM-R: a small random matrix stands in for its embeddings.
"""

from __future__ import annotations

import numpy as np
import torch

from nlpproj.recurrent import (
    Encoded,
    QuestionConditionedBiLSTM,
    RecurrentConfig,
    _pad,
    batches,
    predict_prob,
    train,
)

PAD = 1
TOY = RecurrentConfig(d_proj=8, hidden=4, dropout=0.0, batch_size=4, epochs=3)


def toy_embeddings(vocab: int = 30, dim: int = 12) -> torch.Tensor:
    return torch.randn(vocab, dim, generator=torch.Generator().manual_seed(0))


def toy_model(config: RecurrentConfig = TOY) -> QuestionConditionedBiLSTM:
    torch.manual_seed(0)
    return QuestionConditionedBiLSTM(toy_embeddings(), config, PAD).eval()


@torch.no_grad()
def logit(model, question, context=None) -> float:
    q, q_len = _pad([question], PAD)
    if context is None:
        return float(model(q, q_len))
    c, c_len = _pad([context], PAD)
    return float(model(q, q_len, c, c_len))


def test_batches_cover_every_example_once() -> None:
    data = Encoded([[2]] * 11, [[3] * n for n in (5, 1, 9, 2, 7, 3, 8, 4, 6, 10, 2)])
    for generator in (None, np.random.default_rng(0)):
        flat = np.concatenate(batches(data, 4, generator=generator))
        assert sorted(flat.tolist()) == list(range(11))
    fixed = batches(data, 4)
    assert [len(data.contexts[k]) for k in fixed[0]] == [1, 2, 2, 3]  # sorted by length
    again = batches(data, 4, generator=np.random.default_rng(0))
    assert all(
        np.array_equal(a, b)
        for a, b in zip(batches(data, 4, generator=np.random.default_rng(0)), again, strict=True)
    )


def test_padding_and_packing_do_not_change_a_prediction() -> None:
    model = toy_model()
    question, context = [5, 6, 7], [8, 9]
    alone = logit(model, question, context)
    q, q_len = _pad([question, [4, 5, 6, 7, 8, 9]], PAD)
    c, c_len = _pad([context, [10] * 12], PAD)
    with torch.no_grad():
        batched = float(model(q, q_len, c, c_len)[0])
    assert np.isclose(alone, batched, atol=1e-6)


def test_the_question_conditions_the_context_reading() -> None:
    model = toy_model()
    context = [8, 9, 10, 11]
    assert logit(model, [5, 6], context) != logit(model, [12, 13], context)
    assert logit(model, [5, 6], context) != logit(model, [5, 6], [20, 21])


def test_question_only_ablation_never_reads_the_context() -> None:
    config = RecurrentConfig(**{**TOY.__dict__, "use_context": False})
    model = toy_model(config)
    assert not hasattr(model, "context_lstm")
    assert model.out.in_features == 2 * config.hidden
    assert np.isfinite(logit(model, [5, 6]))


def test_embeddings_stay_frozen_and_out_of_the_saved_state() -> None:
    model = toy_model()
    assert not model.embedding.weight.requires_grad
    assert "embedding.weight" not in model.trainable_state()


def test_training_is_deterministic_and_learns_a_separable_toy_task() -> None:
    # Unanswerable exactly when the question contains token 5.
    rng = np.random.default_rng(1)
    questions = [[int(t) for t in rng.integers(6, 30, size=3)] for _ in range(48)]
    answerable = [k % 4 != 0 for k in range(48)]
    for q, a in zip(questions, answerable, strict=True):
        if not a:
            q[1] = 5
    contexts = [[int(t) for t in rng.integers(6, 30, size=rng.integers(2, 8))] for _ in questions]
    data = Encoded(questions, contexts)
    config = RecurrentConfig(**{**TOY.__dict__, "epochs": 12, "lr": 0.02})

    def run(seed: int):
        return train(
            toy_embeddings(), config, data, answerable, data, answerable,
            seed=seed, device="cpu", pad_id=PAD, log=lambda *_: None,
        )  # fmt: skip

    first, second = run(0), run(0)
    assert np.array_equal(first.validation_prob, second.validation_prob)
    assert [r.train_loss for r in first.history] == [r.train_loss for r in second.history]
    assert first.history[first.best_epoch - 1].validation_macro_f1 == max(
        r.validation_macro_f1 for r in first.history
    )
    assert first.history[first.best_epoch - 1].validation_macro_f1 > 0.9
    # The kept state is the selected epoch's: predicting again gives the same probabilities.
    again = predict_prob(first.model, data, "cpu")
    assert np.allclose(again, first.validation_prob)
    assert first.n_train_examples == 48
