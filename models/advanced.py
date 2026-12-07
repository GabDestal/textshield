"""Transformer classifiers (DistilBERT, RoBERTa, ...) built on Hugging Face.

One code path for every encoder: ``AutoModelForSequenceClassification`` picks the right
architecture from the hub id in the config, so switching DistilBERT -> RoBERTa is a config
change only (``model.name``). The library adds a freshly initialised classification head on top
of the pretrained encoder; we fine-tune everything.
"""

from __future__ import annotations

from collections.abc import Sequence

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def build_hf_classifier(
    name: str, label_names: Sequence[str], max_length: int
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a pretrained encoder with a new classification head, and its tokenizer.

    Args:
        name: HF hub id or local checkpoint directory.
        label_names: Class names; sets ``num_labels`` and readable ``id2label``.
        max_length: Truncation length. Stored as ``tokenizer.model_max_length`` so every caller
            (our training loop, inference, TextAttack's ``HuggingFaceModelWrapper``) truncates
            identically without passing it around.

    Returns:
        ``(model, tokenizer)``.
    """
    id2label = dict(enumerate(label_names))
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=len(label_names),
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
    )
    tokenizer = AutoTokenizer.from_pretrained(name, model_max_length=max_length)
    return model, tokenizer
