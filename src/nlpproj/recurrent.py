"""Part 5: a recurrent answerability classifier over pretrained multilingual subwords.

Representation
--------------
Questions (Arabic, Korean, Telugu) and contexts (English) are split into subwords by the
XLM-R SentencePiece tokenizer, and each subword is represented by its row of XLM-R's
input embedding matrix (Conneau et al., 2020), kept frozen. These are
static vectors, taken before any Transformer layer: the only pretrained space in which
question and passage words are comparable without machine translation. A trainable
linear map projects them to ``d_proj`` dimensions. The tokenizer is also the one the
Part 6 Transformer uses, so the two models see the same input units.

Interaction
-----------
A bidirectional LSTM reads the question, and the concatenation of its two final states is
the question vector ``q``. A second bidirectional LSTM reads the context, with ``q``
appended to every context subword's input, so the state at every context position is
computed from that position's subword *and* the question -- the recurrent counterpart of
the Part 3 labeller's question conjunctions. Its states are max-pooled over time into
``c``, and a linear layer on ``[q; c]`` gives the logit of *unanswerable*.

With ``use_context=False`` the context is never read and the logit comes from ``q``
alone: the question-only ablation.

Training
--------
Binary cross-entropy with the positive (unanswerable) class weighted by the ratio of
answerable to unanswerable training examples, Adam, gradient clipping at 1.0 (as in the
course's Lab 5), dropout on the projected embeddings and on ``[q; c]``. After every epoch
the model is evaluated on validation, and the epoch with the highest validation macro-F1
is kept: the protocol allows model selection on validation. The decision threshold is
0.5 on the weighted model's probability.

Sequences are packed (``pack_padded_sequence``), so padding never enters an LSTM, and
padded positions are excluded from the max-pool. Batches group examples of similar
context length to limit padding; which examples are grouped, and the batch order, come
from a generator seeded with the run's seed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from nlpproj.evaluation import answerability_scores

XLMR_MODEL = "xlm-roberta-base"
# The revision whose tokenizer the Part 2 data report used; pinned so the embeddings and
# the tokenizer always match.
XLMR_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
XLMR_EMBEDDING_KEY = "roberta.embeddings.word_embeddings.weight"


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(XLMR_MODEL, revision=XLMR_REVISION)


def load_embeddings() -> torch.Tensor:
    """XLM-R's input embedding matrix, ``(250002, 768)``, read from the checkpoint file.

    Only this one tensor is read from the safetensors file; the Transformer layers are
    never loaded.
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(XLMR_MODEL, "model.safetensors", revision=XLMR_REVISION)
    with safe_open(path, "pt") as checkpoint:
        return checkpoint.get_tensor(XLMR_EMBEDDING_KEY)


@dataclass(frozen=True)
class RecurrentConfig:
    use_context: bool = True
    d_proj: int = 128
    hidden: int = 64
    dropout: float = 0.3
    lr: float = 1e-3
    batch_size: int = 32
    epochs: int = 10
    grad_clip: float = 1.0
    max_question: int = 64
    max_context: int = 512


@dataclass
class Encoded:
    """Subword ids of every example, truncated, without special tokens."""

    questions: list[list[int]]
    contexts: list[list[int]]

    def __len__(self) -> int:
        return len(self.questions)


def encode(
    tokenizer, questions: Sequence[str], contexts: Sequence[str], config: RecurrentConfig
) -> Encoded:
    """Subword ids of questions and contexts, cut at ``max_question``/``max_context``.

    An empty text keeps one ``<unk>`` so that every sequence has a length of at least 1.
    """

    def ids(texts: Sequence[str], limit: int) -> list[list[int]]:
        out = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        return [row[:limit] or [tokenizer.unk_token_id] for row in out]

    return Encoded(ids(questions, config.max_question), ids(contexts, config.max_context))


def _pad(rows: Sequence[Sequence[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(row) for row in rows], dtype=torch.long)
    padded = torch.full((len(rows), int(lengths.max())), pad_id, dtype=torch.long)
    for k, row in enumerate(rows):
        padded[k, : len(row)] = torch.tensor(row, dtype=torch.long)
    return padded, lengths


def _batch(
    data: Encoded, index: np.ndarray, pad_id: int, use_context: bool, device: str
) -> tuple[torch.Tensor, ...]:
    """Padded question (and, if read, context) ids and lengths of the examples ``index``."""
    q, q_len = _pad([data.questions[k] for k in index], pad_id)
    if not use_context:
        return q.to(device), q_len
    c, c_len = _pad([data.contexts[k] for k in index], pad_id)
    return q.to(device), q_len, c.to(device), c_len


def batches(
    data: Encoded, batch_size: int, *, generator: np.random.Generator | None = None
) -> list[np.ndarray]:
    """Index batches of examples with similar context length.

    Without a generator the order is deterministic (sorted by length), for evaluation.
    With one, examples are shuffled, sorted by length within chunks of 50 batches, and
    the batches are shuffled.
    """
    n = len(data)
    lengths = np.array([len(c) for c in data.contexts])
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


class QuestionConditionedBiLSTM(nn.Module):
    """See the module docstring. Returns the logit of *unanswerable*."""

    def __init__(self, embeddings: torch.Tensor, config: RecurrentConfig, pad_id: int) -> None:
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=True, padding_idx=pad_id)
        self.proj = nn.Linear(embeddings.shape[1], config.d_proj)
        self.drop = nn.Dropout(config.dropout)
        self.question_lstm = nn.LSTM(
            config.d_proj, config.hidden, batch_first=True, bidirectional=True
        )
        width = 2 * config.hidden
        if config.use_context:
            self.context_lstm = nn.LSTM(
                config.d_proj + width, config.hidden, batch_first=True, bidirectional=True
            )
            width += 2 * config.hidden
        self.out = nn.Linear(width, 1)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(self.embedding(ids)))

    def forward(
        self,
        question: torch.Tensor,
        question_lengths: torch.Tensor,
        context: torch.Tensor | None = None,
        context_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            self._embed(question), question_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (final, _) = self.question_lstm(packed)
        q = torch.cat([final[-2], final[-1]], dim=-1)  # forward and backward final states
        parts = [q]
        if self.config.use_context:
            if context is None or context_lengths is None:
                raise ValueError("the model reads the context, but none was given")
            steps = context.shape[1]
            inputs = torch.cat([self._embed(context), q[:, None, :].expand(-1, steps, -1)], -1)
            packed = nn.utils.rnn.pack_padded_sequence(
                inputs, context_lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            states, _ = self.context_lstm(packed)
            states, _ = nn.utils.rnn.pad_packed_sequence(
                states, batch_first=True, padding_value=-math.inf, total_length=steps
            )
            parts.append(states.max(dim=1).values)
        return self.out(self.drop(torch.cat(parts, dim=-1))).squeeze(-1)

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Copies of the trainable parameters (the frozen embeddings are left out)."""
        return {
            name: value.detach().cpu().clone()
            for name, value in self.named_parameters()
            if value.requires_grad
        }


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    validation_macro_f1: float
    seconds: float


@dataclass
class RecurrentRun:
    """One trained model: its selected epoch, history and validation probabilities."""

    seed: int
    config: RecurrentConfig
    best_epoch: int
    history: list[EpochRecord]
    validation_prob: np.ndarray
    train_seconds: float
    n_train_examples: int
    n_trainable_parameters: int
    model: QuestionConditionedBiLSTM

    def summary(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "config": asdict(self.config),
            "best_epoch": self.best_epoch,
            "history": [asdict(record) for record in self.history],
            "train_seconds": round(self.train_seconds, 1),
            "n_train_examples": self.n_train_examples,
            "n_trainable_parameters": self.n_trainable_parameters,
        }


@torch.no_grad()
def predict_prob(
    model: QuestionConditionedBiLSTM, data: Encoded, device: str, batch_size: int = 64
) -> np.ndarray:
    """Probability of *unanswerable* for every example, in input order."""
    model.eval()
    out = np.empty(len(data), dtype=np.float64)
    for index in batches(data, batch_size):
        logits = model(*_batch(data, index, model.pad_id, model.config.use_context, device))
        out[index] = torch.sigmoid(logits).double().cpu().numpy()
    return out


def train(
    embeddings: torch.Tensor,
    config: RecurrentConfig,
    train_data: Encoded,
    train_answerable: Sequence[bool],
    validation_data: Encoded,
    validation_answerable: Sequence[bool],
    *,
    seed: int,
    device: str,
    pad_id: int,
    log=print,
) -> RecurrentRun:
    """Train one model with ``seed`` and keep the epoch with the best validation macro-F1."""
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = QuestionConditionedBiLSTM(embeddings, config, pad_id).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=config.lr)

    target = torch.tensor(~np.asarray(train_answerable, dtype=bool), dtype=torch.float32)
    n_unanswerable = float(target.sum())
    pos_weight = torch.tensor((len(target) - n_unanswerable) / n_unanswerable, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    validation_true = np.asarray(validation_answerable, dtype=bool)

    history: list[EpochRecord] = []
    best: tuple[float, int, dict[str, torch.Tensor], np.ndarray] | None = None
    started = perf_counter()
    for epoch in range(1, config.epochs + 1):
        epoch_start = perf_counter()
        model.train()
        losses = []
        for index in batches(train_data, config.batch_size, generator=generator):
            logits = model(*_batch(train_data, index, pad_id, config.use_context, device))
            loss = loss_fn(logits, target[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, config.grad_clip)
            optimizer.step()
            losses.append(loss.item())
        prob = predict_prob(model, validation_data, device)
        macro_f1 = answerability_scores(validation_true, prob < 0.5)["macro_f1"]
        record = EpochRecord(
            epoch, float(np.mean(losses)), float(macro_f1), round(perf_counter() - epoch_start, 1)
        )
        history.append(record)
        log(
            f"    seed {seed} epoch {epoch}: loss {record.train_loss:.4f} "
            f"validation macro-F1 {macro_f1:.3f} ({record.seconds:.0f}s)"
        )
        if best is None or macro_f1 > best[0]:  # ties keep the earlier epoch
            best = (macro_f1, epoch, model.trainable_state(), prob)
    train_seconds = perf_counter() - started
    assert best is not None
    _, best_epoch, state, prob = best
    model.load_state_dict(state, strict=False)
    return RecurrentRun(
        seed=seed,
        config=config,
        best_epoch=best_epoch,
        history=history,
        validation_prob=prob,
        train_seconds=train_seconds,
        n_train_examples=len(train_data),
        n_trainable_parameters=sum(p.numel() for p in trainable),
        model=model,
    )
