"""Part 7, extension A: machine translation of the questions into English.

The questions are translated with NLLB-200 (the distilled 600M model of Lab 7), one model
for all three languages, which needs each source language's FLORES-200 code and the
target forced as the first generated token. Each distinct question is translated once;
the translations are saved (``results/part7-translations.json``) and the QA model is then
fine-tuned on them exactly as in Part 6 (``scripts/run_integrated_qa.py train
--questions``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

NLLB_MODEL = "facebook/nllb-200-distilled-600M"
NLLB_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
FLORES = {"ar": "arb_Arab", "ko": "kor_Hang", "te": "tel_Telu"}
TARGET = "eng_Latn"


@dataclass(frozen=True)
class TranslationConfig:
    model: str = NLLB_MODEL
    revision: str = NLLB_REVISION
    num_beams: int = 4
    max_new_tokens: int = 64
    batch_size: int = 32


def distinct_questions(questions: Sequence[str], langs: Sequence[str]) -> dict[str, list[str]]:
    """Each language's distinct questions, sorted. A question string in two languages is
    an error, since the translations are looked up by the question alone."""
    by_lang: dict[str, set[str]] = {}
    for question, lang in zip(questions, langs, strict=True):
        by_lang.setdefault(lang, set()).add(question)
    seen: set[str] = set()
    for lang, group in by_lang.items():
        if group & seen:
            raise ValueError(f"{lang}: questions that also occur in another language")
        seen |= group
    return {lang: sorted(group) for lang, group in sorted(by_lang.items())}


def batched_by_length(
    texts: Sequence[str], batch_size: int, translate_batch: Callable[[list[str]], list[str]]
) -> list[str]:
    """``translate_batch`` over batches of similar length, the outputs in input order.

    Sorting by length keeps padding (and therefore time) down; the order of the results
    does not depend on it.
    """
    order = sorted(range(len(texts)), key=lambda k: (len(texts[k]), k))
    out: list[str | None] = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        translated = translate_batch([texts[k] for k in index])
        if len(translated) != len(index):
            raise ValueError("translate_batch returned the wrong number of outputs")
        for k, text in zip(index, translated, strict=True):
            out[k] = text
    return [text for text in out if text is not None]


def load_translator(config: TranslationConfig, device: str):
    """The NLLB tokenizer and model at the pinned revision, on ``device``, in eval mode."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.model, revision=config.revision)
    return tokenizer, model.to(device).eval()


def translate(
    texts: Sequence[str],
    lang: str,
    tokenizer,
    model,
    config: TranslationConfig,
    device: str,
) -> list[str]:
    """English translations of ``texts``, which are in ``lang`` (a key of :data:`FLORES`)."""
    import torch

    tokenizer.src_lang = FLORES[lang]
    target = tokenizer.convert_tokens_to_ids(TARGET)

    def translate_batch(batch: list[str]) -> list[str]:
        inputs = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=target,
                num_beams=config.num_beams,
                max_new_tokens=config.max_new_tokens,
                do_sample=False,
            )
        return [t.strip() for t in tokenizer.batch_decode(generated, skip_special_tokens=True)]

    return batched_by_length(texts, config.batch_size, translate_batch)


def translated_questions(
    questions: Sequence[str], translations: Mapping[str, Mapping[str, str]]
) -> list[str]:
    """Each question replaced by its translation; ``translations`` maps lang -> question
    -> English, as saved by ``scripts/translate_questions.py``. Fails on a missing one."""
    flat = {q: t for group in translations.values() for q, t in group.items()}
    missing = [q for q in questions if q not in flat]
    if missing:
        raise KeyError(f"{len(missing)} questions have no translation, e.g. {missing[0]!r}")
    return [flat[q] for q in questions]
