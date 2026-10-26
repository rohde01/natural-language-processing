"""Part 6: integrated multilingual extractive QA with a fine-tuned XLM-R.

One ``xlm-roberta-base`` model with a span head (start and end logits per subword) is
fine-tuned jointly on Arabic, Korean and Telugu questions over English passages. It
predicts an answer span, or no answer.

Input
-----
Question first, then the passage, in XLM-R's pair layout
``<s> question </s></s> passage </s>`` of at most ``max_length`` (512) subwords. Questions
are cut at ``max_question`` subwords (64; the longest in the data has 63). A passage that
does not fit is split into windows of passage subwords that overlap by ``stride`` (128).
We build the windows ourselves instead of using the tokenizer's
``return_overflowing_tokens`` as Lab 6 does: with transformers 5.16.1 and tokenizers
0.23.2, those windows stop short of the end of 71 training and 15 validation passages,
and 6 training answers lie in the tail that no window covers. :func:`context_windows`
covers every passage subword by construction.

Labels
------
Answerability is read from the ``answerable`` field, never from the answer text: every
unanswerable row of the dataset keeps a string, with ``answer_start == -1``. An answer's
first and last subwords are those overlapping its character range
(:func:`answer_subwords`). A window that contains both is labelled with their positions.
Every other window, and every window of an unanswerable example, is labelled with
position 0, the ``<s>`` token: *no answer in this window*.

Scoring no answer
-----------------
For each window, the *null score* is ``start[<s>] + end[<s>]``, and a span ``(i, j)``
scores ``start[i] + end[j]``. Only spans inside the passage with ``i <= j`` and at most
``max_answer_subwords`` (64) subwords count, searched among the ``n_best`` (20) highest
start and end logits of each window. An example's null score is the minimum over its
windows, and its best span is the highest-scoring one over all windows. The no-answer
score is ``d = null - best``: higher means *no answer*. The system returns the empty
string when ``d > tau``, with ``tau`` chosen on validation
(:func:`nlpproj.evaluation.best_threshold`).

Training
--------
Lab 6's recipe: AdamW with weight decay 0.01 (none on biases and LayerNorm weights),
learning rate 2e-5 with linear warm-up over the first 10% of updates and linear decay to
0, and the model's own loss (the mean cross-entropy of the start and end positions).
Batches of 8 windows, with gradients accumulated over 2 batches (16 windows per update),
clipping at 1.0, and 3 epochs. On CUDA the forward pass runs in fp16 autocast with loss
scaling. Batches group windows of similar length, as in Part 5, to limit padding. The
batch order comes from a generator seeded with the run's seed, and the span head is
initialised after seeding, so a run is fixed by its seed, up to GPU non-determinism.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from nlpproj.recurrent import XLMR_MODEL, XLMR_REVISION
from nlpproj.repro import set_seed

Offsets = list[tuple[int, int]]


@dataclass(frozen=True)
class QAConfig:
    model: str = XLMR_MODEL
    revision: str = XLMR_REVISION
    max_length: int = 512
    stride: int = 128
    max_question: int = 64
    max_answer_subwords: int = 64
    n_best: int = 20
    top_k_saved: int = 5
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    batch_size: int = 8
    grad_accumulation: int = 2
    epochs: int = 3
    grad_clip: float = 1.0
    eval_batch_size: int = 32
    fp16: bool = True  # autocast on CUDA only

    @property
    def n_special(self) -> int:
        return 4  # <s> q </s></s> c </s>


def example_digest(question: str, context: str) -> str:
    """A short fingerprint of a question--passage pair, to align outputs across machines."""
    return hashlib.sha1(f"{question}\x1f{context}".encode()).hexdigest()[:12]


# --------------------------------------------------------------------------------------
# Tokenisation and windows
# --------------------------------------------------------------------------------------


@dataclass
class Tokenized:
    """Subword ids of every question (cut at ``max_question``) and passage, without special
    tokens, and each passage subword's character offsets."""

    question_ids: list[list[int]]
    context_ids: list[list[int]]
    context_offsets: list[Offsets]

    def __len__(self) -> int:
        return len(self.question_ids)


def tokenize(
    tokenizer, questions: Sequence[str], contexts: Sequence[str], max_question: int
) -> Tokenized:
    if len(questions) != len(contexts):
        raise ValueError("questions and contexts must have the same length")
    q = tokenizer(list(questions), add_special_tokens=False)["input_ids"]
    c = tokenizer(list(contexts), add_special_tokens=False, return_offsets_mapping=True)
    return Tokenized(
        [list(row[:max_question]) for row in q],
        [list(row) for row in c["input_ids"]],
        [[(int(s), int(e)) for s, e in row] for row in c["offset_mapping"]],
    )


def pair_input(cls_id: int, sep_id: int, question: Sequence[int], context: Sequence[int]):
    """``<s> question </s></s> context </s>`` and the position of the first context subword."""
    return [cls_id, *question, sep_id, sep_id, *context, sep_id], len(question) + 3


def check_pair_layout(tokenizer) -> None:
    """Raise unless :func:`pair_input` reproduces the tokenizer's own pair encoding."""
    question, context = "Who built it?", "Gustave Eiffel's company built the tower in 1889."
    expected = tokenizer(question, context)["input_ids"]
    q = tokenizer(question, add_special_tokens=False)["input_ids"]
    c = tokenizer(context, add_special_tokens=False)["input_ids"]
    ours, _ = pair_input(tokenizer.cls_token_id, tokenizer.sep_token_id, q, c)
    if list(expected) != ours:
        raise ValueError(f"pair layout differs from the tokenizer's: {expected} vs {ours}")


def context_windows(n_context: int, room: int, stride: int) -> list[tuple[int, int]]:
    """Half-open ranges of passage subwords: each at most ``room`` long, consecutive ones
    overlapping by ``stride``, the first starting at 0 and the last ending at
    ``n_context``. An empty passage gives one empty window."""
    if room <= stride:
        raise ValueError(f"window room {room} must exceed the stride {stride}")
    windows = []
    start = 0
    while True:
        end = min(start + room, n_context)
        windows.append((start, end))
        if end >= n_context:
            return windows
        start = end - stride


def answer_subwords(offsets: Offsets, start_char: int, end_char: int) -> tuple[int, int] | None:
    """First and last (inclusive) subword overlapping ``[start_char, end_char)``, if any.

    A subword with an empty offset range (``start == end``) overlaps nothing.
    """
    covered = [k for k, (s, e) in enumerate(offsets) if s < end_char and e > start_char and s < e]
    return (covered[0], covered[-1]) if covered else None


@dataclass
class Windows:
    """Model inputs: one row per window, with the example it belongs to."""

    input_ids: list[list[int]]
    example: np.ndarray  # index of the example in the Tokenized input
    context_start: np.ndarray  # position of the window's first passage subword
    context_range: list[tuple[int, int]]  # the window's passage subwords [a, b)
    start_positions: np.ndarray  # labels; 0 (<s>) for no answer in the window
    end_positions: np.ndarray

    def __len__(self) -> int:
        return len(self.input_ids)


def build_windows(
    tokenized: Tokenized,
    config: QAConfig,
    cls_id: int,
    sep_id: int,
    *,
    answerable: Sequence[bool] | None = None,
    answer_starts: Sequence[int] | None = None,
    answers: Sequence[str] | None = None,
) -> Windows:
    """Windows of every example; labelled if ``answerable``, ``answer_starts`` and
    ``answers`` are given (unlabelled windows get position 0)."""
    labelled = answerable is not None
    if labelled and (answer_starts is None or answers is None):
        raise ValueError("labels need answerable, answer_starts and answers together")
    input_ids, example, context_start, context_range, starts, ends = [], [], [], [], [], []
    for k in range(len(tokenized)):
        q, c, offsets = (
            tokenized.question_ids[k],
            tokenized.context_ids[k],
            tokenized.context_offsets[k],
        )
        target = None
        if labelled and answerable[k]:
            start_char = int(answer_starts[k])
            target = answer_subwords(offsets, start_char, start_char + len(answers[k]))
            if target is None:
                raise ValueError(f"example {k}: the answer overlaps no passage subword")
        room = config.max_length - len(q) - config.n_special
        for a, b in context_windows(len(c), room, config.stride):
            ids, first = pair_input(cls_id, sep_id, q, c[a:b])
            start = end = 0
            if target is not None and a <= target[0] and target[1] < b:
                start, end = first + target[0] - a, first + target[1] - a
            input_ids.append(ids)
            example.append(k)
            context_start.append(first)
            context_range.append((a, b))
            starts.append(start)
            ends.append(end)
    return Windows(
        input_ids,
        np.array(example, dtype=np.int64),
        np.array(context_start, dtype=np.int64),
        context_range,
        np.array(starts, dtype=np.int64),
        np.array(ends, dtype=np.int64),
    )


def window_statistics(
    windows: Windows, tokenized: Tokenized, answerable: Sequence[bool], answer_starts, answers
) -> dict[str, int]:
    """Counts for the reproducibility record: windows, multi-window examples, answers that
    no window contains whole, and labelled answer windows whose subwords give back the
    exact answer string."""
    per_example = np.bincount(windows.example, minlength=len(tokenized))
    labelled = np.flatnonzero(windows.start_positions > 0)
    covered = set(windows.example[labelled].tolist())
    exact = 0
    for w in labelled:
        k = int(windows.example[w])
        a = windows.context_range[w][0]
        first = int(windows.context_start[w])
        offsets = tokenized.context_offsets[k]
        s = offsets[a + int(windows.start_positions[w]) - first][0]
        e = offsets[a + int(windows.end_positions[w]) - first][1]
        start_char = int(answer_starts[k])
        exact += (s, e) == (start_char, start_char + len(answers[k]))
    answerable_index = [k for k in range(len(tokenized)) if answerable[k]]
    return {
        "examples": len(tokenized),
        "windows": len(windows),
        "examples_with_several_windows": int((per_example > 1).sum()),
        "max_windows_per_example": int(per_example.max()) if len(per_example) else 0,
        "answerable_examples": len(answerable_index),
        "answer_windows": int(len(labelled)),
        "answers_in_no_window": int(sum(k not in covered for k in answerable_index)),
        "answer_windows_with_exact_text": int(exact),
    }


# --------------------------------------------------------------------------------------
# Batching
# --------------------------------------------------------------------------------------


def length_batches(
    lengths: Sequence[int], batch_size: int, *, generator: np.random.Generator | None = None
) -> list[np.ndarray]:
    """Index batches of similar length, as in Part 5.

    Without a generator the order is deterministic (sorted by length), for evaluation.
    With one, items are shuffled, sorted by length within chunks of 50 batches, and the
    batches are shuffled.
    """
    lengths = np.asarray(lengths)
    n = len(lengths)
    if generator is None:
        order = np.argsort(lengths, kind="stable")
        return [order[k : k + batch_size] for k in range(0, n, batch_size)]
    order = generator.permutation(n)
    chunk = batch_size * 50
    out: list[np.ndarray] = []
    for start in range(0, n, chunk):
        part = order[start : start + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        out.extend(part[k : k + batch_size] for k in range(0, len(part), batch_size))
    return [out[k] for k in generator.permutation(len(out))]


def collate(windows: Windows, index: np.ndarray, pad_id: int, device: str) -> dict:
    rows = [windows.input_ids[k] for k in index]
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for r, row in enumerate(rows):
        ids[r, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[r, : len(row)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def _autocast(device: str, config: QAConfig):
    if device == "cuda" and config.fp16:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


# --------------------------------------------------------------------------------------
# Model and training
# --------------------------------------------------------------------------------------


def load_tokenizer(config: QAConfig | None = None):
    from transformers import AutoTokenizer

    config = config or QAConfig()
    return AutoTokenizer.from_pretrained(config.model, revision=config.revision)


def load_model(config: QAConfig, seed: int):
    """The pretrained encoder with a new span head, initialised after seeding with ``seed``."""
    from transformers import AutoModelForQuestionAnswering

    set_seed(seed)
    return AutoModelForQuestionAnswering.from_pretrained(
        config.model, revision=config.revision, dtype=torch.float32
    )


def optimizer_and_schedule(model: nn.Module, config: QAConfig, total_updates: int):
    """Lab 6's AdamW parameter groups and linear warm-up/decay schedule."""
    from transformers import get_linear_schedule_with_warmup

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {
            "params": [p for n, p in named if not any(nd in n for nd in no_decay)],
            "weight_decay": config.weight_decay,
        },
        {"params": [p for n, p in named if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=config.lr)
    warmup = round(config.warmup_ratio * total_updates)
    return optimizer, get_linear_schedule_with_warmup(optimizer, warmup, total_updates), warmup


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    updates: int
    seconds: float


def updates_per_epoch(n_windows: int, config: QAConfig) -> int:
    return math.ceil(math.ceil(n_windows / config.batch_size) / config.grad_accumulation)


def train_epochs(
    model: nn.Module,
    windows: Windows,
    config: QAConfig,
    *,
    seed: int,
    device: str,
    pad_id: int,
    log=print,
) -> Iterator[EpochRecord]:
    """Fine-tune ``model`` on labelled ``windows``, yielding after every epoch.

    The caller evaluates the model between epochs (it is left in eval mode) and keeps
    the epoch it selects.
    """
    generator = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device)
    total = config.epochs * updates_per_epoch(len(windows), config)
    optimizer, schedule, _ = optimizer_and_schedule(model, config, total)
    use_scaler = device == "cuda" and config.fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    lengths = [len(row) for row in windows.input_ids]
    starts = torch.as_tensor(windows.start_positions)
    ends = torch.as_tensor(windows.end_positions)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for epoch in range(1, config.epochs + 1):
        epoch_start = perf_counter()
        model.train()
        losses: list[float] = []
        updates = 0
        batches = length_batches(lengths, config.batch_size, generator=generator)
        optimizer.zero_grad(set_to_none=True)
        for b, index in enumerate(batches, start=1):
            inputs = collate(windows, index, pad_id, device)
            with _autocast(device, config):
                out = model(
                    **inputs,
                    start_positions=starts[index].to(device),
                    end_positions=ends[index].to(device),
                )
            loss = out.loss.float()
            losses.append(loss.item())
            scaler.scale(loss / config.grad_accumulation).backward()
            if b % config.grad_accumulation == 0 or b == len(batches):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
            if b % 200 == 0:
                log(f"    epoch {epoch} batch {b}/{len(batches)} loss {np.mean(losses[-200:]):.4f}")
        model.eval()
        yield EpochRecord(epoch, float(np.mean(losses)), updates, perf_counter() - epoch_start)


@torch.no_grad()
def predict_logits(
    model: nn.Module, windows: Windows, config: QAConfig, *, device: str, pad_id: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Start and end logits of every window (float32, unpadded), in window order."""
    model.eval()
    model.to(device)
    start: list[np.ndarray] = [np.empty(0, np.float32)] * len(windows)
    end: list[np.ndarray] = [np.empty(0, np.float32)] * len(windows)
    lengths = [len(row) for row in windows.input_ids]
    for index in length_batches(lengths, config.eval_batch_size):
        with _autocast(device, config):
            out = model(**collate(windows, index, pad_id, device))
        s = out.start_logits.float().cpu().numpy()
        e = out.end_logits.float().cpu().numpy()
        for r, k in enumerate(index):
            start[k] = s[r, : lengths[k]]
            end[k] = e[r, : lengths[k]]
    return start, end


# --------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------


@dataclass
class ExampleOutput:
    """An example's null score and its best spans as ``(char_start, char_end, score)``,
    highest score first (empty if the passage has no subwords)."""

    null: float
    spans: list[tuple[int, int, float]]

    @property
    def no_answer_score(self) -> float:
        """``null - best``; infinite if there is no span, so the example always abstains."""
        return self.null - self.spans[0][2] if self.spans else math.inf

    def best_text(self, context: str) -> str:
        return context[self.spans[0][0] : self.spans[0][1]] if self.spans else ""


def decode(
    windows: Windows,
    tokenized: Tokenized,
    start_logits: Sequence[np.ndarray],
    end_logits: Sequence[np.ndarray],
    config: QAConfig,
) -> list[ExampleOutput]:
    """Null score and best spans of every example (see the module docstring).

    The same character span found in two overlapping windows keeps its higher score.
    Spans whose character range is empty are skipped.
    """
    null = np.full(len(tokenized), np.inf)
    candidates: list[dict[tuple[int, int], float]] = [{} for _ in range(len(tokenized))]
    for w in range(len(windows)):
        k = int(windows.example[w])
        s_logits, e_logits = start_logits[w], end_logits[w]
        null[k] = min(null[k], float(s_logits[0] + e_logits[0]))
        a, b = windows.context_range[w]
        first = int(windows.context_start[w])
        if b == a:
            continue
        context_s = s_logits[first : first + b - a]
        context_e = e_logits[first : first + b - a]
        top_s = np.argsort(-context_s, kind="stable")[: config.n_best]
        top_e = np.argsort(-context_e, kind="stable")[: config.n_best]
        offsets = tokenized.context_offsets[k]
        found = candidates[k]
        for i in top_s:
            for j in top_e:
                if j < i or j - i + 1 > config.max_answer_subwords:
                    continue
                span = (offsets[a + i][0], offsets[a + j][1])
                if span[1] <= span[0]:
                    continue
                score = float(context_s[i] + context_e[j])
                if score > found.get(span, -math.inf):
                    found[span] = score
    outputs = []
    for k in range(len(tokenized)):
        ranked = sorted(candidates[k].items(), key=lambda item: (-item[1], item[0]))
        spans = [(s, e, score) for (s, e), score in ranked[: config.top_k_saved]]
        outputs.append(ExampleOutput(float(null[k]), spans))
    return outputs


def outputs_to_json(outputs: Sequence[ExampleOutput]) -> dict[str, list]:
    """Compact, rounded form of decoded outputs for the per-seed results file."""
    return {
        "null": [round(o.null, 4) for o in outputs],
        "spans": [[[s, e, round(score, 4)] for s, e, score in o.spans] for o in outputs],
    }


def outputs_from_json(data: dict[str, list]) -> list[ExampleOutput]:
    return [
        ExampleOutput(float(null), [(int(s), int(e), float(score)) for s, e, score in spans])
        for null, spans in zip(data["null"], data["spans"], strict=True)
    ]


# --------------------------------------------------------------------------------------
# Frozen checkpoints (Part 8)
# --------------------------------------------------------------------------------------

FROZEN_FILE = "part6-frozen.json"  # written next to every saved checkpoint by training


def load_checkpoint(path) -> tuple[nn.Module, object, QAConfig, dict]:
    """A saved checkpoint, its tokenizer, its config and its frozen record (seed, epoch,
    threshold, questions), as written by ``scripts/run_integrated_qa.py train --save``."""
    import json
    from pathlib import Path

    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    path = Path(path)
    frozen = json.loads((path / FROZEN_FILE).read_text("utf-8"))
    config = QAConfig(**frozen["config"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForQuestionAnswering.from_pretrained(path, dtype=torch.float32)
    return model.eval(), tokenizer, config, frozen


def predict_outputs(
    model: nn.Module,
    tokenizer,
    config: QAConfig,
    questions: Sequence[str],
    contexts: Sequence[str],
    *,
    device: str,
) -> list[ExampleOutput]:
    """Decoded outputs of a trained model on unlabelled question--passage pairs."""
    tokenized = tokenize(tokenizer, questions, contexts, config.max_question)
    windows = build_windows(tokenized, config, tokenizer.cls_token_id, tokenizer.sep_token_id)
    start, end = predict_logits(
        model, windows, config, device=device, pad_id=tokenizer.pad_token_id
    )
    return decode(windows, tokenized, start, end, config)
