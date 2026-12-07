"""Training: batching, one optimisation step, and tiny end-to-end runs on synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from models.baseline import BiLSTMClassifier, Vocab
from models.utils import BiLSTMConfig
from src.inference import BiLSTMTextClassifier, load_classifier
from src.training import bucketed_batches, run_training
from src.tuning import run_grid
from tests.conftest import make_config


def test_bucketed_batches_cover_everything_once() -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 50, size=103)
    batches = bucketed_batches(lengths, batch_size=8, multiplier=4, rng=rng)
    flat = np.concatenate(batches)
    assert sorted(flat.tolist()) == list(range(103))
    assert max(len(b) for b in batches) == 8


def test_bucketed_batches_reduce_padding_and_are_seeded() -> None:
    lengths = np.random.default_rng(1).integers(1, 60, size=2000)

    def padding(mult: int, seed: int) -> int:
        bs = bucketed_batches(lengths, 32, mult, np.random.default_rng(seed))
        return int(sum(lengths[b].max() * len(b) - lengths[b].sum() for b in bs))

    assert padding(50, 0) < padding(1, 0) / 3
    a = bucketed_batches(lengths, 32, 50, np.random.default_rng(5))
    b = bucketed_batches(lengths, 32, 50, np.random.default_rng(5))
    assert all((x == y).all() for x, y in zip(a, b, strict=True))


def test_one_training_step_reduces_loss(toy_splits: dict[str, pd.DataFrame]) -> None:
    torch.manual_seed(0)
    cfg = BiLSTMConfig(16, 16, 1, 0.0, 1, 100, True)
    tr = toy_splits["train"].head(64)
    vocab = Vocab.build(tr["text"], 1, 100, True)
    clf = BiLSTMTextClassifier(
        BiLSTMClassifier(len(vocab), 2, cfg), vocab, cfg, ["n", "p"], 32, 64, torch.device("cpu")
    )
    opt = torch.optim.Adam(clf.model.parameters(), lr=1e-2)
    y = torch.tensor(tr["label"].to_numpy())
    texts = tr["text"].tolist()
    losses = []
    for _ in range(2):
        loss = nn.functional.cross_entropy(clf._logits(texts), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[1] < losses[0]
    assert all(p.grad is not None for p in clf.model.parameters() if p.requires_grad)


def _run(cfg, toy_splits, tmp_path: Path, seed: int = 0, **kw):  # type: ignore[no-untyped-def]
    return run_training(
        cfg,
        seed,
        results_dir=tmp_path / "res" / str(seed),
        ckpt_dir=tmp_path / "ckpt" / str(seed),
        device="cpu",
        splits=toy_splits,
        **kw,
    )


def test_run_training_tfidf(toy_splits: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    cfg = make_config(tmp_path, "tfidf_logreg_sst2.yaml", {"model": {"tfidf": {"min_df": 1}}})
    m = _run(cfg, toy_splits, tmp_path)
    assert m["test"]["accuracy"] > 0.9
    res = tmp_path / "res" / "0"
    for f in ("metrics.json", "predictions_test.csv", "classification_report.txt"):
        assert (res / f).exists()
    preds = pd.read_csv(res / "predictions_test.csv")
    assert list(preds.columns) == ["test_idx", "label", "pred", "prob_negative", "prob_positive"]
    assert json.loads((res / "metrics.json").read_text())["seed"] == 0
    with pytest.raises(FileExistsError):  # never overwrite results
        _run(cfg, toy_splits, tmp_path)


def test_run_training_bilstm_learns_and_reloads(
    toy_splits: dict[str, pd.DataFrame], tmp_path: Path
) -> None:
    cfg = make_config(
        tmp_path,
        "bilstm_sst2.yaml",
        {
            "model": {"bilstm": {"embedding_dim": 16, "hidden_dim": 16, "min_freq": 1}},
            "training": {
                "epochs": 8,
                "batch_size": 16,
                "learning_rate": 1e-2,
                "early_stopping_patience": 100,
            },
        },
    )
    m = _run(cfg, toy_splits, tmp_path)
    assert m["test"]["accuracy"] > 0.9
    hist = m["train"]["history"]
    assert len(hist) == 8 * cfg.training.evals_per_epoch  # type: ignore[union-attr]
    # Reported metrics are those of the reloaded best checkpoint.
    clf = load_classifier(tmp_path / "ckpt" / "0")
    acc = (clf.predict(toy_splits["test"]["text"].tolist()) == toy_splits["test"]["label"]).mean()
    assert acc == pytest.approx(m["test"]["accuracy"])


def test_early_stopping(toy_splits: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    cfg = make_config(
        tmp_path,
        "bilstm_sst2.yaml",
        {"training": {"epochs": 20, "learning_rate": 0.0, "early_stopping_patience": 2}},
    )  # lr=0 => no improvement after the first eval
    m = _run(cfg, toy_splits, tmp_path)
    assert m["train"]["stopped_early"]
    assert len(m["train"]["history"]) == 3


def test_run_training_hf_tiny(
    toy_splits: dict[str, pd.DataFrame], tmp_path: Path, tiny_hf_dir: Path
) -> None:
    cfg = make_config(
        tmp_path,
        "distilbert_sst2.yaml",
        {
            "model": {"name": str(tiny_hf_dir)},
            "training": {"epochs": 1, "batch_size": 16, "learning_rate": 1e-3},
        },
    )
    small = {k: v.head(64) for k, v in toy_splits.items()}
    m = _run(cfg, small, tmp_path)
    assert {"accuracy", "macro_f1", "per_class"} <= set(m["test"])
    assert m["num_parameters"] > 0
    assert (tmp_path / "ckpt" / "0" / "config.json").exists()


def test_tuning_never_touches_test(toy_splits: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    cfg = make_config(
        tmp_path,
        "tfidf_logreg_sst2.yaml",
        {"model": {"tfidf": {"min_df": 1}}, "tuning": {"values": [0.01, 1.0]}},
    )
    poisoned = dict(toy_splits, test=toy_splits["test"].assign(text=None))  # would crash if used
    import src.training as training

    orig = training.load_processed
    training.load_processed = lambda *a, **k: poisoned  # type: ignore[assignment]
    try:
        grid = run_grid(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu")
    finally:
        training.load_processed = orig  # type: ignore[assignment]
    assert list(grid["value"].sort_values()) == [0.01, 1.0]
    assert (tmp_path / "res" / cfg.experiment_name / "tuning" / "grid.csv").exists()
    with pytest.raises(FileExistsError):
        run_grid(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu")
