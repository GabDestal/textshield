"""Tests for data/scripts/download_data.py (offline: summary logic only)."""

from __future__ import annotations

from data.scripts.download_data import format_summary, summarize_splits
from src.preprocessing import DATASET_SPECS


def test_summarize_splits_counts_and_unlabelled() -> None:
    spec = DATASET_SPECS["sst2"]
    ds = {
        "train": {"label": [0, 1, 1, 1]},
        "test": {"label": [-1, -1]},  # SST-2 hidden test labels
    }
    s = summarize_splits(ds, spec)
    assert s["train"] == {"size": 4, "classes": {"negative": 1, "positive": 3}}
    assert s["test"] == {"size": 2, "classes": {"<unlabelled:-1>": 2}}
    text = format_summary("sst2", s)
    assert "positive=3 (75.0%)" in text


def test_specs_are_consistent() -> None:
    assert set(DATASET_SPECS) == {"sst2", "ag_news"}
    assert len(DATASET_SPECS["ag_news"].label_names) == 4
