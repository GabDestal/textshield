"""Tests for src/preprocessing.py (offline, synthetic data)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.utils import REPO_ROOT, load_config
from src.preprocessing import (
    DATASET_SPECS,
    MANIFEST_VERSION,
    clean_text,
    filter_frames,
    load_processed,
    preprocess_dataset,
    sample_attack_subset,
    split_train_val,
)

DATA_CFG = load_config(REPO_ROOT / "configs" / "distilbert_sst2.yaml").data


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
        ("-lrb- a -rrb- n utterly charming", "( a ) n utterly charming"),  # SetFit PTB tokens
        ("-LSB- x -RSB- -lcb- y -rcb-", "[ x ] { y }"),
        ("well-lrbacked", "well-lrbacked"),  # only whole PTB tokens
        ("", ""),
    ],
)
def test_clean_text(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


def _frame(texts: list[str], labels: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"orig_idx": range(len(texts)), "text": texts, "label": labels})


def test_filter_frames_without_val() -> None:
    train = _frame(["a", "a", "", "b", "leak", "c", "bad"], [0, 0, 1, 1, 0, 1, 5])
    test = _frame(["leak", "t", ""], [0, 1, 0])
    tr, te, va, stats = filter_frames(train, test, num_labels=2)
    assert va is None
    assert list(tr["text"]) == ["a", "b", "c"]
    assert list(te["text"]) == ["leak", "t"]
    assert stats["train_dropped_empty_or_invalid"] == 2
    assert stats["train_dropped_duplicates"] == 1
    assert stats["overlap_test_in_train"] == 1
    assert stats["train_dropped_eval_leakage"] == 1
    assert stats["test_dropped_empty_or_invalid"] == 1


def test_filter_frames_with_val_reports_and_removes_overlaps() -> None:
    train = _frame(["a", "v1", "t1", "b"], [0, 1, 0, 1])
    val = _frame(["v1", "v2", "t2"], [1, 0, 1])
    test = _frame(["t1", "t2", "t3"], [0, 1, 0])
    tr, te, va, stats = filter_frames(train, test, num_labels=2, val=val)
    assert stats["overlap_val_in_train"] == 1
    assert stats["overlap_test_in_train"] == 1
    assert stats["overlap_test_in_val"] == 1
    assert stats["val_dropped_test_overlap"] == 1
    assert list(tr["text"]) == ["a", "b"]  # v1 and t1 leaked -> removed from train
    assert va is not None and list(va["text"]) == ["v1", "v2"]  # t2 is a test text
    assert list(te["text"]) == ["t1", "t2", "t3"]  # test never altered


def test_filter_reports_conflicting_labels() -> None:
    train = _frame(["x", "x", "y"], [0, 1, 0])
    _, _, _, stats = filter_frames(train, _frame(["z"], [0]), num_labels=2)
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
    assert list(a["text"]) == list(test["text"].iloc[a["test_idx"]])
    assert len(sample_attack_subset(test, 10_000, seed=1)) == len(test)


def test_attack_subset_ignores_global_rng() -> None:
    test = _balanced(50)
    np.random.seed(0)
    a = sample_attack_subset(test, 10, seed=5)
    np.random.seed(999)
    b = sample_attack_subset(test, 10, seed=5)
    pd.testing.assert_frame_equal(a, b)


def _raw(prefix: str, n: int, k: int) -> pd.DataFrame:
    return pd.DataFrame(
        {"text": [f"{prefix} #39;doc {i}" for i in range(n)], "label": [i % k for i in range(n)]}
    )


def test_preprocess_carves_val_when_no_official_val(tmp_path: Path) -> None:
    assert DATASET_SPECS["ag_news"].val is None
    raw = {"train": _raw("train", 400, 4), "test": _raw("test", 80, 4)}
    cfg = dataclasses.replace(DATA_CFG, attack_subset_size=30, val_fraction=0.25)
    out = tmp_path / "ag_news"

    m = preprocess_dataset("ag_news", raw, cfg, out)
    assert m["manifest_version"] == MANIFEST_VERSION
    assert m["val_origin"].startswith("stratified")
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
        preprocess_dataset("ag_news", raw, cfg, out)
    m2 = preprocess_dataset("ag_news", raw, cfg, out, force=True)
    assert m2["sha256"] == m["sha256"]  # rerun is byte-identical


def test_preprocess_fresh_clone_verifies_committed_manifest(tmp_path: Path) -> None:
    # A fresh clone has the committed manifest.json but not the git-ignored outputs.
    raw = {"train": _raw("train", 400, 4), "test": _raw("test", 80, 4)}
    cfg = dataclasses.replace(DATA_CFG, attack_subset_size=30, val_fraction=0.25)
    out = tmp_path / "ag_news"
    preprocess_dataset("ag_news", raw, cfg, out)
    manifest_bytes = (out / "manifest.json").read_bytes()
    outputs = ["train.parquet", "val.parquet", "test.parquet", "attack_subset.csv"]

    for f in outputs:
        (out / f).unlink()
    m = preprocess_dataset("ag_news", raw, cfg, out)  # no --force needed
    assert all((out / f).exists() for f in outputs)
    assert (out / "manifest.json").read_bytes() == manifest_bytes  # left untouched
    assert m["sizes"]["attack_subset"] == 30

    tampered = json.loads(manifest_bytes)
    tampered["sha256"]["test"] = "0" * 64
    (out / "manifest.json").write_text(json.dumps(tampered), encoding="utf-8")
    for f in outputs:
        (out / f).unlink()
    with pytest.raises(ValueError, match="test"):
        preprocess_dataset("ag_news", raw, cfg, out)
    assert not any((out / f).exists() for f in outputs)  # nothing written on drift


def test_preprocess_uses_official_val_for_sst2(tmp_path: Path) -> None:
    spec = DATASET_SPECS["sst2"]
    assert spec.val is not None and spec.test.hf_path == "SetFit/sst2"
    raw = {
        "train": pd.DataFrame(
            {"text": ["good", "bad", "val one", "fine", "test one"], "label": [1, 0, 1, 1, 0]}
        ),
        "val": _raw("val", 20, 2).assign(text=lambda d: ["val one"] + list(d.text[1:])),
        "test": _raw("test", 40, 2).assign(text=lambda d: ["test one"] + list(d.text[1:])),
    }
    cfg = dataclasses.replace(DATA_CFG, attack_subset_size=10)
    m = preprocess_dataset("sst2", raw, cfg, tmp_path / "sst2")
    assert m["val_origin"] == "official validation split"
    assert m["sizes"] == {"train": 3, "val": 20, "test": 40, "attack_subset": 10}
    assert m["filter_stats"]["overlap_val_in_train"] == 1
    assert m["filter_stats"]["overlap_test_in_train"] == 1
    assert m["filter_stats"]["train_dropped_eval_leakage"] == 2
    assert set(m["sources"]) == {"train", "val", "test"}


def test_preprocess_requires_all_roles(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="val"):
        preprocess_dataset(
            "sst2", {"train": _raw("a", 10, 2), "test": _raw("b", 10, 2)}, DATA_CFG, tmp_path
        )


def test_attack_subset_independent_of_training_seed(tmp_path: Path) -> None:
    raw = {"train": _raw("s", 100, 2), "val": _raw("v", 30, 2), "test": _raw("t", 60, 2)}
    cfg = dataclasses.replace(DATA_CFG, attack_subset_size=20)
    # Different training seeds share data_cfg.split_seed -> identical subset.
    m1 = preprocess_dataset("sst2", raw, cfg, tmp_path / "a")
    m2 = preprocess_dataset("sst2", raw, cfg, tmp_path / "b")
    assert m1["sha256"]["attack_subset"] == m2["sha256"]["attack_subset"]
