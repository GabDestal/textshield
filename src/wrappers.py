"""TextAttack model wrappers for every model type, so Phase 3 attacks any model the same way.

TextAttack only needs ``wrapper(list[str]) -> scores [n, num_labels]``:

* TF-IDF + LogReg and BiLSTM: thin wrappers around our :class:`TextClassifier`
  (``predict_proba``), i.e. the exact code path used to compute clean accuracy.
* Hugging Face: TextAttack's own ``HuggingFaceModelWrapper``. It returns logits (TextAttack
  softmaxes internally) and also implements ``get_grad``, which gradient-based
  word-importance (e.g. A2T adversarial training, Phase 4) requires. Truncation is identical to
  our inference path because the max length is stored in ``tokenizer.model_max_length``.

Usage:
    wrapper = build_model_wrapper(load_classifier("checkpoints/bilstm_sst2/42"))
"""

from __future__ import annotations

from typing import Any

import numpy as np
from textattack.models.wrappers import HuggingFaceModelWrapper, ModelWrapper

from src.inference import (
    BiLSTMTextClassifier,
    HFTextClassifier,
    SklearnTextClassifier,
    TextClassifier,
)


class _ProbaWrapper(ModelWrapper):
    """Delegate TextAttack queries to ``TextClassifier.predict_proba``."""

    def __init__(self, classifier: TextClassifier) -> None:
        """Wrap a classifier.

        Args:
            classifier: Any trained :class:`TextClassifier`.
        """
        self.classifier = classifier
        # TextAttack inspects `.model` in a few places (e.g. to print the model name).
        self.model: Any = getattr(classifier, "model", None) or getattr(
            classifier, "pipeline", None
        )

    def __call__(self, text_input_list: list[str], **kwargs: Any) -> np.ndarray:
        """Score a batch of texts.

        Args:
            text_input_list: Raw strings (possibly perturbed by the attack).
            **kwargs: Ignored (TextAttack may pass extra arguments).

        Returns:
            ``[n, num_labels]`` probabilities.
        """
        return self.classifier.predict_proba(text_input_list)


class SklearnPipelineWrapper(_ProbaWrapper):
    """TF-IDF + LogReg pipeline.

    TextAttack's ``SklearnModelWrapper`` wants vectorizer and model separately; our pipeline
    already maps raw strings to probabilities.
    """


class BiLSTMWrapper(_ProbaWrapper):
    """BiLSTM with our train-only vocabulary; unseen words (e.g. typos) map to ``<unk>``."""


def build_model_wrapper(classifier: TextClassifier) -> ModelWrapper:
    """Pick the right TextAttack wrapper for a classifier.

    Args:
        classifier: A trained classifier, e.g. from ``load_classifier``.

    Returns:
        A TextAttack ``ModelWrapper``.

    Raises:
        TypeError: For an unknown classifier type.
    """
    if isinstance(classifier, SklearnTextClassifier):
        return SklearnPipelineWrapper(classifier)
    if isinstance(classifier, BiLSTMTextClassifier):
        return BiLSTMWrapper(classifier)
    if isinstance(classifier, HFTextClassifier):
        classifier.model.eval()  # HuggingFaceModelWrapper does not switch modes itself
        return HuggingFaceModelWrapper(classifier.model, classifier.tokenizer)
    raise TypeError(f"No TextAttack wrapper for {type(classifier).__name__}")
