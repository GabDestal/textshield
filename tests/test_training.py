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
from models.utils import BiLSTMConfig, override_config
from src.inference import BiLSTMTextClassifier, load_classifier
from src.training import bucketed_batches, finished_run_matches, main, run_training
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
        losses.append(loss.item())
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
    poisoned = dict(toy_splits, test=toy_splits["test"].assign(text=None))  # crashes if used
    grid = run_grid(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=poisoned)
    assert list(grid["value"].sort_values()) == [0.01, 1.0]
    out = tmp_path / "res" / cfg.experiment_name / "tuning"
    assert (out / "grid.csv").exists()
    for tag in ("C=0.01", "C=1"):
        m = json.loads((out / tag / "0" / "metrics.json").read_text())
        assert "test" not in m and "test" not in m["data_sha256"]


def test_tuning_rejects_stale_grid_points(
    toy_splits: dict[str, pd.DataFrame], tmp_path: Path
) -> None:
    cfg = make_config(
        tmp_path,
        "tfidf_logreg_sst2.yaml",
        {"model": {"tfidf": {"min_df": 1}}, "tuning": {"values": [1.0]}},
    )
    run_grid(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=toy_splits)
    changed = dict(toy_splits, train=toy_splits["train"].head(300))  # new data version
    with pytest.raises(RuntimeError, match="different data"):
        run_grid(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=changed)


def test_metrics_log_hardware_timing_and_data(
    toy_splits: dict[str, pd.DataFrame], tmp_path: Path
) -> None:
    cfg = make_config(tmp_path, "tfidf_logreg_sst2.yaml", {"model": {"tfidf": {"min_df": 1}}})
    m = _run(cfg, toy_splits, tmp_path)
    hw = m["hardware"]
    assert hw["cpu"] and hw["cpu"] != "unknown"
    assert "gpu" in hw and hw["device"] == "cpu"
    assert m["timing"]["train_s"] > 0
    assert m["timing"]["total_s"] >= m["timing"]["train_s"]
    assert set(m["data_sha256"]) == {"train", "val", "test"}


def test_tuning_resumes_and_extends(
    toy_splits: dict[str, pd.DataFrame], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.tuning as tuning

    cfg = make_config(
        tmp_path,
        "tfidf_logreg_sst2.yaml",
        {"model": {"tfidf": {"min_df": 1}}, "tuning": {"values": [0.01, 1.0]}},
    )
    # Simulate a disconnect after the first grid point finished.
    first = tmp_path / "res" / cfg.experiment_name / "tuning" / "C=0.01" / "0"
    run_training(
        override_config(cfg, "model.logreg.C", 0.01),
        0,
        results_dir=first,
        ckpt_dir=tmp_path / "c0",
        evaluate_test=False,
        device="cpu",
        splits=toy_splits,
    )
    calls: list[float] = []
    real = tuning.run_training

    def spy(c, *a, **k):  # type: ignore[no-untyped-def]
        calls.append(c.model.logreg.C)
        return real(c, *a, **k)

    monkeypatch.setattr(tuning, "run_training", spy)
    grid = run_grid(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=toy_splits)
    assert calls == [1.0]  # only the unfinished point was trained
    assert len(grid) == 2
    gj = json.loads((first.parent.parent / "grid.json").read_text())
    assert gj["hardware"]["cpu"] and gj["total_train_time_s"] > 0

    # Extending the grid by one value trains only the new point and rebuilds the summary.
    wider = override_config(cfg, "tuning.values", [0.01, 1.0, 10.0])
    grid = run_grid(wider, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=toy_splits)
    assert calls == [1.0, 10.0]
    assert len(grid) == 3


def test_tuning_rejects_points_from_another_config(
    toy_splits: dict[str, pd.DataFrame], tmp_path: Path
) -> None:
    cfg = make_config(
        tmp_path,
        "tfidf_logreg_sst2.yaml",
        {"model": {"tfidf": {"min_df": 1}}, "tuning": {"values": [1.0]}},
    )
    run_grid(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=toy_splits)
    other = override_config(cfg, "model.tfidf.max_features", 10)
    with pytest.raises(RuntimeError, match="different config"):
        run_grid(other, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=toy_splits)


def test_finished_run_matches(toy_splits: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    cfg = make_config(tmp_path, "tfidf_logreg_sst2.yaml", {"model": {"tfidf": {"min_df": 1}}})
    run_dir = tmp_path / "res" / "0"
    assert not finished_run_matches(run_dir, cfg)
    _run(cfg, toy_splits, tmp_path)
    assert finished_run_matches(run_dir, cfg)
    assert finished_run_matches(run_dir, override_config(cfg, "tuning.values", [5.0]))
    with pytest.raises(RuntimeError, match="different config"):
        finished_run_matches(run_dir, override_config(cfg, "model.logreg.C", 0.5))


def test_cli_skip_existing(toy_splits: dict[str, pd.DataFrame], tmp_path: Path) -> None:
    cfg = make_config(tmp_path, "tfidf_logreg_sst2.yaml", {"model": {"tfidf": {"min_df": 1}}})
    cfg_path = tmp_path / "test_tfidf_logreg_sst2.yaml"
    _run(cfg, toy_splits, tmp_path)  # finished run at res/0 with this config
    res_root = tmp_path / "root"
    (res_root / cfg.experiment_name).mkdir(parents=True)
    (tmp_path / "res" / "0").rename(res_root / cfg.experiment_name / "0")
    main(
        [
            "--config",
            str(cfg_path),
            "--seed",
            "0",
            "--skip-existing",
            "--results-root",
            str(res_root),
            "--checkpoint-root",
            str(tmp_path / "ck"),
        ]
    )
    assert not (tmp_path / "ck").exists()  # skipped: nothing retrained
