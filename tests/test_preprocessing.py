"""Tests for src/preprocessing.py (offline, synthetic data)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from models.utils import REPO_ROOT, load_config
from src.preprocessing import (
    DATASET_SPECS,
    clean_text,
    filter_frames,
    load_processed,
    preprocess_dataset,
    sample_attack_subset,
    split_train_val,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Wall St.#39;s bears", "Wall St.'s bears"),
        ("&lt;b&gt;Bold&lt;/b&gt; news", "Bold news"),
        ("line one\\line two", "line one line two"),
        ("  lots   of\tspace \n", "lots of space"),
        ("ｆｕｌｌｗｉｄｔｈ", "fullwidth"),
        ("it 's not good !", "it 's not good !"),  # punctuation/negation untouched
        ("Not GOOD", "Not GOOD"),  # casing untouched
        ("", ""),
    ],
)
def test_clean_text(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


def _frame(texts: list[str], labels: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"orig_idx": range(len(texts)), "text": texts, "label": labels})


def test_filter_frames() -> None:
    train = _frame(["a", "a", "", "b", "leak", "c", "bad"], [0, 0, 1, 1, 0, 1, 5])
    test = _frame(["leak", "t", ""], [0, 1, 0])
    tr, te, stats = filter_frames(train, test, num_labels=2)
    assert list(tr["text"]) == ["a", "b", "c"]
    assert list(te["text"]) == ["leak", "t"]
    assert stats["train_dropped_empty_or_invalid"] == 2
    assert stats["train_dropped_duplicates"] == 1
    assert stats["train_dropped_test_leakage"] == 1
    assert stats["test_dropped_empty_or_invalid"] == 1


def test_filter_reports_conflicting_labels() -> None:
    train = _frame(["x", "x", "y"], [0, 1, 0])
    _, _, stats = filter_frames(train, _frame(["z"], [0]), num_labels=2)
    assert stats["train_texts_with_conflicting_labels"] == 1


def _balanced(n: int, num_labels: int = 2) -> pd.DataFrame:
    return _frame([f"text {i}" for i in range(n)], [i % num_labels for i in range(n)])


def test_split_train_val_stratified_disjoint() -> None:
    df = _balanced(1000)
    tr, va = split_train_val(df, 0.1, seed=0)
    assert len(va) == 100 and len(tr) == 900
    assert set(tr["text"]).isdisjoint(va["text"])
    assert va["label"].value_counts().to_dict() == {0: 50, 1: 50}


def test_split_train_val_deterministic() -> None:
    df = _balanced(200)
    a = split_train_val(df, 0.2, seed=3)[1]
    b = split_train_val(df, 0.2, seed=3)[1]
    pd.testing.assert_frame_equal(a, b)


def test_split_train_val_bad_fraction() -> None:
    with pytest.raises(ValueError):
        split_train_val(_balanced(10), 1.5, seed=0)


def test_attack_subset_deterministic_and_capped() -> None:
    test = _balanced(50)
    a = sample_attack_subset(test, 20, seed=1)
    b = sample_attack_subset(test, 20, seed=1)
    c = sample_attack_subset(test, 20, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a["test_idx"].equals(c["test_idx"])
    assert a["test_idx"].is_unique and a["test_idx"].is_monotonic_increasing
    # rows match the test set at test_idx
    assert list(a["text"]) == list(test["text"].iloc[a["test_idx"]])
    assert len(sample_attack_subset(test, 10_000, seed=1)) == len(test)


def test_attack_subset_ignores_global_rng() -> None:
    import numpy as np

    test = _balanced(50)
    np.random.seed(0)
    a = sample_attack_subset(test, 10, seed=5)
    np.random.seed(999)
    b = sample_attack_subset(test, 10, seed=5)
    pd.testing.assert_frame_equal(a, b)


def test_preprocess_dataset_end_to_end(tmp_path: Path) -> None:
    spec = DATASET_SPECS["ag_news"]
    n_train, n_test = 400, 80
    raw = {
        spec.train_split: pd.DataFrame(
            {
                "text": [f"train #39;doc {i}" for i in range(n_train)],
                "label": [i % 4 for i in range(n_train)],
            }
        ),
        spec.test_split: pd.DataFrame(
            {
                "text": [f"test doc {i}" for i in range(n_test)],
                "label": [i % 4 for i in range(n_test)],
            }
        ),
    }
    cfg = load_config(REPO_ROOT / "configs" / "distilbert_sst2.yaml")
    data_cfg = dataclasses.replace(cfg.data, attack_subset_size=30, val_fraction=0.25)
    out = tmp_path / "ag_news"

    m = preprocess_dataset("ag_news", raw, data_cfg, out)
    assert m["sizes"] == {"train": 300, "val": 100, "test": 80, "attack_subset": 30}
    assert m["class_distribution"]["val"] == {
        "World": 25,
        "Sports": 25,
        "Business": 25,
        "Sci/Tech": 25,
    }
    for f in ("train.parquet", "val.parquet", "test.parquet", "attack_subset.csv"):
        assert (out / f).exists()
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["dataset"] == "ag_news"

    loaded = load_processed("ag_news", tmp_path)
    assert loaded["train"]["text"].str.contains("'doc").all()  # cleaned
    assert len(loaded["attack_subset"]) == 30

    with pytest.raises(FileExistsError):
        preprocess_dataset("ag_news", raw, data_cfg, out)
    m2 = preprocess_dataset("ag_news", raw, data_cfg, out, force=True)
    assert m2["sha256"] == m["sha256"]  # rerun is byte-identical


def test_attack_subset_independent_of_training_seed(tmp_path: Path) -> None:
    spec = DATASET_SPECS["sst2"]
    raw = {
        spec.train_split: pd.DataFrame(
            {"sentence": [f"s {i}" for i in range(100)], "label": [i % 2 for i in range(100)]}
        ),
        spec.test_split: pd.DataFrame(
            {"sentence": [f"t {i}" for i in range(60)], "label": [i % 2 for i in range(60)]}
        ),
    }
    cfg = load_config(REPO_ROOT / "configs" / "distilbert_sst2.yaml")
    data_cfg = dataclasses.replace(cfg.data, attack_subset_size=20)
    # Different training seeds share data_cfg.split_seed -> identical subset.
    m1 = preprocess_dataset("sst2", raw, data_cfg, tmp_path / "a")
    m2 = preprocess_dataset("sst2", raw, data_cfg, tmp_path / "b")
    assert m1["sha256"]["attack_subset"] == m2["sha256"]["attack_subset"]
