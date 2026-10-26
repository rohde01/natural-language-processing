"""The Part 6 QA pipeline: windows, labels, decoding and training, on toy inputs.

No test downloads anything: a whitespace tokenizer stands in for XLM-R's, and a tiny
randomly initialised XLM-R stands in for the pretrained model. The one test that checks
the pair layout against the real tokenizer runs only if it is in the local cache.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
import torch

from nlpproj.integrated_qa import (
    ExampleOutput,
    QAConfig,
    Windows,
    answer_subwords,
    build_windows,
    check_pair_layout,
    context_windows,
    decode,
    length_batches,
    outputs_from_json,
    outputs_to_json,
    pair_input,
    predict_logits,
    predict_outputs,
    tokenize,
    train_epochs,
    updates_per_epoch,
    window_statistics,
)

CLS, PAD, SEP = 0, 1, 2


class WhitespaceTokenizer:
    """Each whitespace-separated word is one subword, with its character offsets."""

    cls_token_id, pad_token_id, sep_token_id = CLS, PAD, SEP

    @staticmethod
    def _encode(text: str) -> tuple[list[int], list[tuple[int, int]]]:
        words = list(re.finditer(r"\S+", text))
        ids = [3 + sum(map(ord, w.group())) % 40 for w in words]
        return ids, [(w.start(), w.end()) for w in words]

    def __call__(
        self, text, text_pair=None, *, add_special_tokens=True, return_offsets_mapping=False
    ):
        if isinstance(text, list):
            encoded = [self._encode(t) for t in text]
            out = {"input_ids": [ids for ids, _ in encoded]}
            if return_offsets_mapping:
                out["offset_mapping"] = [offsets for _, offsets in encoded]
            return out
        ids, _ = self._encode(text)
        if text_pair is not None and add_special_tokens:
            ids, _ = pair_input(CLS, SEP, ids, self._encode(text_pair)[0])
        return {"input_ids": ids}


TOK = WhitespaceTokenizer()
SMALL = QAConfig(max_length=16, stride=3, max_question=4, max_answer_subwords=4, n_best=5)


def passage(n: int) -> str:
    return " ".join(f"w{k}" for k in range(n))


def windows_for(questions, contexts, answerable, starts, answers, config=SMALL):
    tokenized = tokenize(TOK, questions, contexts, config.max_question)
    windows = build_windows(
        tokenized,
        config,
        CLS,
        SEP,
        answerable=answerable,
        answer_starts=starts,
        answers=answers,
    )
    return tokenized, windows


@pytest.mark.parametrize("n", [0, 1, 7, 9, 10, 23, 100])
@pytest.mark.parametrize("room,stride", [(9, 3), (10, 0), (5, 4)])
def test_windows_cover_every_passage_subword(n, room, stride) -> None:
    windows = context_windows(n, room, stride)
    assert windows[0][0] == 0 and windows[-1][1] == n
    covered = set()
    for a, b in windows:
        assert 0 <= a <= b <= n and b - a <= room
        covered.update(range(a, b))
    assert covered == set(range(n))
    for (_, b1), (a2, _) in zip(windows, windows[1:], strict=False):
        assert b1 - a2 == stride  # consecutive windows overlap by exactly the stride


def test_room_must_exceed_the_stride() -> None:
    with pytest.raises(ValueError):
        context_windows(10, 3, 3)


def test_answer_subwords_skip_empty_offsets() -> None:
    offsets = [(0, 3), (4, 4), (4, 9), (9, 10), (11, 15)]
    assert answer_subwords(offsets, 4, 10) == (2, 3)
    assert answer_subwords(offsets, 5, 6) == (2, 2)  # inside one subword
    assert answer_subwords(offsets, 20, 25) is None


def test_answer_at_character_zero() -> None:
    tokenized, windows = windows_for(["who ?"], ["Eiffel built it"], [True], [0], ["Eiffel"])
    assert len(windows) == 1
    first = int(windows.context_start[0])
    assert first == 2 + 3  # <s> who ? </s></s>
    assert (windows.start_positions[0], windows.end_positions[0]) == (first, first)
    ids, _ = pair_input(CLS, SEP, tokenized.question_ids[0], tokenized.context_ids[0])
    assert windows.input_ids[0] == ids


def test_answer_in_the_third_window() -> None:
    context = passage(30)
    start = context.index("w21")
    tokenized, windows = windows_for(["q"], [context], [True], [start], ["w21 w22"])
    # room = 16 - 1 - 4 = 11 passage subwords per window, a step of 8
    assert windows.context_range[:4] == [(0, 11), (8, 19), (16, 27), (24, 30)]
    labelled = np.flatnonzero(windows.start_positions > 0).tolist()
    assert labelled == [2]
    a = windows.context_range[2][0]
    first = int(windows.context_start[2])
    offsets = tokenized.context_offsets[0]
    s = offsets[a + windows.start_positions[2] - first][0]
    e = offsets[a + windows.end_positions[2] - first][1]
    assert context[s:e] == "w21 w22"


def test_answer_split_across_windows_is_labelled_where_whole() -> None:
    context = passage(30)
    start = context.index("w10")  # w10 w11 w12: crosses the end of the first window
    _, windows = windows_for(["q"], [context], [True], [start], ["w10 w11 w12"])
    assert np.flatnonzero(windows.start_positions > 0).tolist() == [1]


def test_unanswerable_rows_point_to_cls_whatever_their_answer_text() -> None:
    # The dataset's unanswerable rows keep an answer string with answer_start -1.
    _, windows = windows_for(["q"], [passage(30)], [False], [-1], ["w3"])
    assert len(windows) == 4
    assert (windows.start_positions == 0).all() and (windows.end_positions == 0).all()


def test_question_is_cut_and_never_crowds_out_the_passage() -> None:
    tokenized, windows = windows_for(["a b c d e f g"], [passage(5)], [False], [-1], [""])
    assert len(tokenized.question_ids[0]) == SMALL.max_question
    assert all(len(ids) <= SMALL.max_length for ids in windows.input_ids)


def test_window_statistics() -> None:
    contexts = [passage(30), "x y z"]
    starts = [contexts[0].index("w21"), -1]
    tokenized, windows = windows_for(["q", "q"], contexts, [True, False], starts, ["w21", "y"])
    stats = window_statistics(windows, tokenized, [True, False], starts, ["w21", "y"])
    assert stats["windows"] == 5 and stats["examples_with_several_windows"] == 1
    assert stats["answer_windows"] == 1 and stats["answers_in_no_window"] == 0
    assert stats["answer_windows_with_exact_text"] == 1


def peaked_logits(windows: Windows, positions: dict[int, tuple[int, int]]):
    """Logits of 0 everywhere except +5 at a window's start/end, and <s> at -1."""
    start, end = [], []
    for w, ids in enumerate(windows.input_ids):
        s = np.zeros(len(ids), np.float32)
        e = np.zeros(len(ids), np.float32)
        s[0] = e[0] = -1.0
        if w in positions:
            s[positions[w][0]] += 5
            e[positions[w][1]] += 5
        start.append(s)
        end.append(e)
    return start, end


def test_labels_round_trip_through_decoding() -> None:
    context = passage(30)
    start = context.index("w21")
    tokenized, windows = windows_for(["q"], [context], [True], [start], ["w21 w22"])
    labelled = {2: (int(windows.start_positions[2]), int(windows.end_positions[2]))}
    s, e = peaked_logits(windows, labelled)
    [out] = decode(windows, tokenized, s, e, SMALL)
    assert out.best_text(context) == "w21 w22"
    assert math.isclose(out.spans[0][2], 10.0)
    assert math.isclose(out.null, -2.0) and math.isclose(out.no_answer_score, -12.0)


def test_decoding_respects_the_span_constraints() -> None:
    context = passage(30)
    tokenized, windows = windows_for(["q"], [context], [False], [-1], [""])
    rng = np.random.default_rng(0)
    s = [rng.normal(size=len(ids)).astype(np.float32) for ids in windows.input_ids]
    e = [rng.normal(size=len(ids)).astype(np.float32) for ids in windows.input_ids]
    # Make the question token and <s> the highest logits: they must never start a span.
    for w in range(len(windows)):
        s[w][1] += 100
        e[w][1] += 100
    config = QAConfig(**{**SMALL.__dict__, "top_k_saved": 50, "n_best": 11})
    [out] = decode(windows, tokenized, s, e, config)
    offsets = tokenized.context_offsets[0]
    starts = {o[0]: k for k, o in enumerate(offsets)}
    ends = {o[1]: k for k, o in enumerate(offsets)}
    for cs, ce, _ in out.spans:
        i, j = starts[cs], ends[ce]  # on passage subword boundaries
        assert i <= j and j - i + 1 <= config.max_answer_subwords
    assert len({(cs, ce) for cs, ce, _ in out.spans}) == len(out.spans)  # deduplicated
    scores = [score for _, _, score in out.spans]
    assert scores == sorted(scores, reverse=True)
    assert math.isclose(
        out.null, min(float(a[0] + b[0]) for a, b in zip(s, e, strict=True)), rel_tol=1e-6
    )


def test_an_example_without_spans_always_abstains() -> None:
    out = ExampleOutput(null=1.0, spans=[])
    assert out.no_answer_score == math.inf and out.best_text("anything") == ""


def test_outputs_json_round_trip() -> None:
    outs = [ExampleOutput(-1.23456, [(0, 3, 4.56789), (4, 9, 1.0)]), ExampleOutput(0.5, [])]
    back = outputs_from_json(outputs_to_json(outs))
    assert back[0].spans[0] == (0, 3, 4.5679) and back[0].null == -1.2346
    assert back[1].spans == []


def test_length_batches_cover_every_item_once() -> None:
    lengths = [5, 1, 9, 2, 7, 3, 8, 4, 6, 10, 2]
    for generator in (None, np.random.default_rng(0)):
        flat = np.concatenate(length_batches(lengths, 4, generator=generator))
        assert sorted(flat.tolist()) == list(range(11))


def test_updates_per_epoch_flushes_a_partial_accumulation() -> None:
    config = QAConfig(batch_size=8, grad_accumulation=2)
    assert updates_per_epoch(16, config) == 1
    assert updates_per_epoch(17, config) == 2  # 3 batches: one full update, one partial
    assert updates_per_epoch(40, config) == 3


def tiny_model(seed: int = 0):
    from transformers import XLMRobertaConfig, XLMRobertaForQuestionAnswering

    torch.manual_seed(seed)
    config = XLMRobertaConfig(
        vocab_size=50,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=40,
        type_vocab_size=1,
        pad_token_id=PAD,
        bos_token_id=CLS,
        eos_token_id=SEP,
    )
    return XLMRobertaForQuestionAnswering(config)


def toy_training_set():
    contexts = [passage(n) for n in (6, 12, 25, 8, 30, 4)]
    answers = ["w2", "w7 w8", "w20", "", "w0", ""]
    answerable = [bool(a) for a in answers]
    starts = [c.index(a) if a else -1 for c, a in zip(contexts, answers, strict=True)]
    return windows_for(["q a"] * 6, contexts, answerable, starts, answers)


def test_training_runs_and_is_deterministic_on_cpu() -> None:
    config = QAConfig(**{**SMALL.__dict__, "batch_size": 2, "epochs": 2, "lr": 1e-3})
    _, windows = toy_training_set()
    runs = []
    for _ in range(2):
        model = tiny_model()
        records = list(
            train_epochs(model, windows, config, seed=0, device="cpu", pad_id=PAD, log=lambda _: 0)
        )
        assert [r.epoch for r in records] == [1, 2]
        assert all(r.updates == updates_per_epoch(len(windows), config) for r in records)
        assert all(np.isfinite(r.train_loss) for r in records)
        runs.append(predict_logits(model, windows, config, device="cpu", pad_id=PAD))
    for a, b in zip(runs[0][0] + runs[0][1], runs[1][0] + runs[1][1], strict=True):
        assert np.array_equal(a, b)
    # Batched prediction gives each window the logits it gets alone.
    model = tiny_model()
    alone = predict_logits(
        model,
        windows,
        QAConfig(**{**config.__dict__, "eval_batch_size": 1}),
        device="cpu",
        pad_id=PAD,
    )
    batched = predict_logits(model, windows, config, device="cpu", pad_id=PAD)
    for a, b in zip(alone[0], batched[0], strict=True):
        assert np.allclose(a, b, atol=1e-5)


def test_pair_layout_matches_the_real_tokenizer(monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from nlpproj.integrated_qa import load_tokenizer

    try:
        tokenizer = load_tokenizer()
    except Exception as error:  # not in the local cache
        pytest.skip(f"XLM-R tokenizer not cached: {error}")
    check_pair_layout(tokenizer)
    check_pair_layout(TOK)


def test_predict_outputs_matches_the_explicit_pipeline() -> None:
    model = tiny_model()
    questions, contexts = ["q a", "q b"], [passage(25), passage(6)]
    tokenized = tokenize(TOK, questions, contexts, SMALL.max_question)
    windows = build_windows(tokenized, SMALL, CLS, SEP)
    start, end = predict_logits(model, windows, SMALL, device="cpu", pad_id=PAD)
    expected = decode(windows, tokenized, start, end, SMALL)
    got = predict_outputs(model, TOK, SMALL, questions, contexts, device="cpu")
    assert got == expected
