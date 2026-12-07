"""Model loading and prediction: one interface for every model type.

Every trained model is exposed as a :class:`TextClassifier` with
``predict_proba(list[str]) -> np.ndarray[n, num_labels]``. Training-time evaluation, the
TextAttack wrappers (``src/wrappers.py``) and the Streamlit demo all go through this interface,
so the model that is attacked is byte-for-byte the model whose clean accuracy is reported.

A checkpoint directory always contains ``meta.json`` (model type, label names, max length) plus
type-specific files, so :func:`load_classifier` needs nothing but the directory.
"""

from __future__ import annotations

import dataclasses
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from models.baseline import BiLSTMClassifier, Vocab, pad_batch
from models.utils import BiLSTMConfig, get_device

META_FILE = "meta.json"


class TextClassifier(ABC):
    """Common interface: raw strings in, class probabilities out."""

    model_type: str

    def __init__(self, label_names: Sequence[str]) -> None:
        """Store class names.

        Args:
            label_names: Class names indexed by label id.
        """
        self.label_names = list(label_names)

    @abstractmethod
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Class probabilities.

        Args:
            texts: Raw input strings.

        Returns:
            ``[len(texts), num_labels]`` float array, rows sum to 1.
        """

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Argmax predictions.

        Args:
            texts: Raw input strings.

        Returns:
            ``[len(texts)]`` int array.
        """
        return self.predict_proba(texts).argmax(axis=1)

    def _meta(self) -> dict[str, Any]:
        """Base metadata written to ``meta.json``."""
        return {"model_type": self.model_type, "label_names": self.label_names}

    @abstractmethod
    def save(self, directory: str | Path) -> None:
        """Write a self-describing checkpoint.

        Args:
            directory: Target directory (created if needed).
        """


def _write_meta(directory: Path, meta: dict[str, Any]) -> None:
    """Write ``meta.json``.

    Args:
        directory: Checkpoint directory.
        meta: Metadata mapping.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


class SklearnTextClassifier(TextClassifier):
    """TF-IDF + LogReg pipeline."""

    model_type = "tfidf_logreg"

    def __init__(self, pipeline: Pipeline, label_names: Sequence[str]) -> None:
        """Wrap a fitted pipeline.

        Args:
            pipeline: Fitted ``tfidf -> clf`` pipeline.
            label_names: Class names.
        """
        super().__init__(label_names)
        self.pipeline = pipeline

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """See :meth:`TextClassifier.predict_proba`."""
        return self.pipeline.predict_proba(list(texts))

    def save(self, directory: str | Path) -> None:
        """See :meth:`TextClassifier.save`."""
        directory = Path(directory)
        _write_meta(directory, self._meta())
        joblib.dump(self.pipeline, directory / "pipeline.joblib")


class TorchTextClassifier(TextClassifier):
    """Shared batching / eval-mode handling for PyTorch models."""

    model: torch.nn.Module

    def __init__(self, label_names: Sequence[str], batch_size: int, device: torch.device) -> None:
        """Store inference settings.

        Args:
            label_names: Class names.
            batch_size: Inference batch size.
            device: Device the model lives on.
        """
        super().__init__(label_names)
        self.batch_size = batch_size
        self.device = device

    @abstractmethod
    def _logits(self, texts: list[str]) -> torch.Tensor:
        """Logits for one batch (model already in eval mode, no grad)."""

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """See :meth:`TextClassifier.predict_proba`.

        Switches to eval mode (no dropout) and restores the previous mode afterwards, so it can
        be called mid-training for validation.
        """
        texts = list(texts)
        if not texts:
            return np.zeros((0, len(self.label_names)), dtype=np.float32)
        # Process in length order (minimal padding), then restore the caller's order.
        order = np.argsort([len(t) for t in texts], kind="stable")
        sorted_texts = [texts[i] for i in order]
        was_training = self.model.training
        self.model.eval()
        out = []
        try:
            with torch.no_grad():
                for i in range(0, len(sorted_texts), self.batch_size):
                    logits = self._logits(sorted_texts[i : i + self.batch_size])
                    out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        finally:
            self.model.train(was_training)
        probs = np.empty((len(texts), out[0].shape[1]), dtype=np.float32)
        probs[order] = np.concatenate(out)
        return probs


class BiLSTMTextClassifier(TorchTextClassifier):
    """BiLSTM + our vocabulary."""

    model_type = "bilstm"

    def __init__(
        self,
        model: BiLSTMClassifier,
        vocab: Vocab,
        cfg: BiLSTMConfig,
        label_names: Sequence[str],
        max_length: int,
        batch_size: int,
        device: torch.device,
    ) -> None:
        """Wrap a BiLSTM.

        Args:
            model: The network.
            vocab: Train-split vocabulary.
            cfg: Architecture config (saved so the checkpoint can be rebuilt).
            label_names: Class names.
            max_length: Token truncation length.
            batch_size: Inference batch size.
            device: Device.
        """
        super().__init__(label_names, batch_size, device)
        self.model = model.to(device)
        self.vocab = vocab
        self.cfg = cfg
        self.max_length = max_length

    def encode(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Texts -> padded ids and lengths on the model device.

        Args:
            texts: Raw strings.

        Returns:
            ``(input_ids, lengths)``.
        """
        ids, lengths = pad_batch([self.vocab.encode(t, self.max_length) for t in texts])
        return ids.to(self.device), lengths

    def _logits(self, texts: list[str]) -> torch.Tensor:
        """See :meth:`TorchTextClassifier._logits`."""
        return self.model(*self.encode(texts))

    def save(self, directory: str | Path) -> None:
        """See :meth:`TextClassifier.save`."""
        directory = Path(directory)
        meta = self._meta() | {
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "bilstm": dataclasses.asdict(self.cfg),
        }
        _write_meta(directory, meta)
        torch.save(self.model.state_dict(), directory / "model.pt")
        self.vocab.save(directory / "vocab.json")


class HFTextClassifier(TorchTextClassifier):
    """Hugging Face sequence classifier + tokenizer."""

    model_type = "hf"

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        label_names: Sequence[str],
        batch_size: int,
        device: torch.device,
    ) -> None:
        """Wrap a HF model.

        Args:
            model: Sequence-classification model.
            tokenizer: Matching tokenizer (``model_max_length`` = truncation length).
            label_names: Class names.
            batch_size: Inference batch size.
            device: Device.
        """
        super().__init__(label_names, batch_size, device)
        self.model = model.to(device)
        self.tokenizer = tokenizer

    def encode(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Tokenize with dynamic padding and truncation to ``model_max_length``.

        Args:
            texts: Raw strings.

        Returns:
            Model inputs on the model device.
        """
        enc = self.tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def _logits(self, texts: list[str]) -> torch.Tensor:
        """See :meth:`TorchTextClassifier._logits`."""
        return self.model(**self.encode(texts)).logits

    def save(self, directory: str | Path) -> None:
        """See :meth:`TextClassifier.save`."""
        directory = Path(directory)
        _write_meta(directory, self._meta() | {"batch_size": self.batch_size})
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)


def load_classifier(
    directory: str | Path, device: str | None = None, batch_size: int | None = None
) -> TextClassifier:
    """Rebuild any saved classifier from its checkpoint directory.

    Args:
        directory: Checkpoint directory containing ``meta.json``.
        device: Device override (default: auto).
        batch_size: Inference batch size override (default: value saved at training time).

    Returns:
        A ready-to-use :class:`TextClassifier` in eval mode.

    Raises:
        ValueError: On an unknown model type.
    """
    directory = Path(directory)
    meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    labels = meta["label_names"]
    kind = meta["model_type"]
    if kind == "tfidf_logreg":
        return SklearnTextClassifier(joblib.load(directory / "pipeline.joblib"), labels)
    dev = get_device(device)
    bs = batch_size or meta["batch_size"]
    if kind == "bilstm":
        cfg = BiLSTMConfig(**meta["bilstm"])
        vocab = Vocab.load(directory / "vocab.json")
        model = BiLSTMClassifier(len(vocab), len(labels), cfg)
        model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu"))
        model.eval()
        return BiLSTMTextClassifier(model, vocab, cfg, labels, meta["max_length"], bs, dev)
    if kind == "hf":
        model = AutoModelForSequenceClassification.from_pretrained(directory).eval()
        tokenizer = AutoTokenizer.from_pretrained(directory)
        return HFTextClassifier(model, tokenizer, labels, bs, dev)
    raise ValueError(f"Unknown model_type {kind!r} in {directory / META_FILE}")
