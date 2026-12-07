"""TextAttack wrappers: output format on 5 examples for each model type."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from textattack.models.wrappers import HuggingFaceModelWrapper, ModelWrapper

from models.advanced import build_hf_classifier
from models.baseline import BiLSTMClassifier, Vocab, build_tfidf_logreg
from models.utils import REPO_ROOT, BiLSTMConfig, LogRegConfig, TfidfConfig, load_config
from src.inference import (
    BiLSTMTextClassifier,
    HFTextClassifier,
    SklearnTextClassifier,
    TextClassifier,
    load_classifier,
)
from src.wrappers import BiLSTMWrapper, SklearnPipelineWrapper, build_model_wrapper

LABELS = ["negative", "positive"]
CPU = torch.device("cpu")


def _five(toy_splits: dict[str, pd.DataFrame]) -> list[str]:
    return toy_splits["test"]["text"].head(5).tolist()


def _check(wrapper: ModelWrapper, clf: TextClassifier, texts: list[str]) -> None:
    out = np.asarray(wrapper(texts))
    assert out.shape == (5, 2)
    assert np.isfinite(out).all()
    # Same decision as the classifier used for clean accuracy.
    np.testing.assert_array_equal(out.argmax(axis=1), clf.predict(texts))


def test_sklearn_wrapper(toy_splits: dict[str, pd.DataFrame]) -> None:
    tr = toy_splits["train"]
    pipe = build_tfidf_logreg(TfidfConfig(1000, 1, 1, 1, True, True), LogRegConfig(1.0, 200), 0)
    clf = SklearnTextClassifier(pipe.fit(tr["text"], tr["label"]), LABELS)
    w = build_model_wrapper(clf)
    assert isinstance(w, SklearnPipelineWrapper)
    texts = _five(toy_splits)
    _check(w, clf, texts)
    np.testing.assert_allclose(np.asarray(w(texts)).sum(axis=1), 1.0, rtol=1e-6)


def test_bilstm_wrapper(toy_splits: dict[str, pd.DataFrame]) -> None:
    cfg = BiLSTMConfig(8, 8, 1, 0.0, 1, 100, True)
    vocab = Vocab.build(toy_splits["train"]["text"], 1, 100, True)
    clf = BiLSTMTextClassifier(BiLSTMClassifier(len(vocab), 2, cfg), vocab, cfg, LABELS, 32, 2, CPU)
    w = build_model_wrapper(clf)
    assert isinstance(w, BiLSTMWrapper)
    texts = _five(toy_splits)
    _check(w, clf, texts)
    # Attack-style perturbations (typos -> <unk>) must still produce valid scores.
    assert np.asarray(w(["gooood movvie", "", "!!!", "the", "x" * 300])).shape == (5, 2)


def test_hf_wrapper(toy_splits: dict[str, pd.DataFrame], tiny_hf_dir: Path) -> None:
    model, tok = build_hf_classifier(str(tiny_hf_dir), LABELS, max_length=16)
    clf = HFTextClassifier(model, tok, LABELS, batch_size=2, device=CPU)
    w = build_model_wrapper(clf)
    assert isinstance(w, HuggingFaceModelWrapper)
    texts = _five(toy_splits)
    _check(w, clf, texts)  # HF wrapper returns logits; argmax must agree


def _trained_checkpoints() -> list[Path]:
    """Real checkpoints to test.

    ``TEXTSHIELD_CHECKPOINT_ROOT`` overrides ``checkpoints/`` (e.g. a Kaggle input folder).
    ``TEXTSHIELD_REQUIRE_MODELS=distilbert_sst2,roberta_sst2`` tests every seed of those models
    and makes them required: a missing checkpoint fails instead of being silently skipped.
    """
    root = Path(os.environ.get("TEXTSHIELD_CHECKPOINT_ROOT", REPO_ROOT / "checkpoints"))
    required = [m for m in os.environ.get("TEXTSHIELD_REQUIRE_MODELS", "").split(",") if m]
    if required:
        return [
            root / m / str(seed)
            for m in required
            for seed in load_config(REPO_ROOT / "configs" / f"{m}.yaml").seeds
        ]
    names = ["tfidf_logreg_sst2", "bilstm_sst2", "distilbert_sst2", "roberta_sst2"]
    return [root / n / "42" for n in names if (root / n / "42" / "meta.json").exists()]


@pytest.mark.slow
@pytest.mark.parametrize("ckpt", _trained_checkpoints(), ids=lambda p: f"{p.parent.name}-{p.name}")
def test_wrappers_on_real_checkpoints(ckpt: Path) -> None:
    """On trained SST-2 models: 5 attack-subset examples through wrapper == classifier."""
    from src.preprocessing import load_processed

    assert (ckpt / "meta.json").exists(), f"missing checkpoint {ckpt}"
    texts = load_processed("sst2", "data/processed")["attack_subset"]["text"].head(5).tolist()
    clf = load_classifier(ckpt, device="cpu")
    _check(build_model_wrapper(clf), clf, texts)
