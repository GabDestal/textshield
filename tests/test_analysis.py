"""Tests for src/analysis.py (Phase 5 analysis) on small synthetic inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.baseline import Vocab
from models.utils import REPO_ROOT
from src.analysis import (
    at_label_noise,
    capacity_hypothesis,
    check_not_degraded,
    defended_experiments,
    effort_table,
    fooled_rate,
    n_computed,
    outcome_transitions,
    parse_words_changed,
    selected_train_loss,
    subword_stats,
    transitions_table,
    unk_stats,
)


def test_parse_words_changed() -> None:
    assert parse_words_changed("much -> such; anything -> aniything") == [
        ("much", "such"),
        ("anything", "aniything"),
    ]
    assert parse_words_changed(float("nan")) == []
    assert parse_words_changed("") == []


def test_outcome_transitions_counts() -> None:
    ref = np.array([[1, 1, 0, 0], [1, 0, 0, 1]], dtype=bool)
    cmp = np.array([[1, 0, 1, 0], [1, 1, 0, 1]], dtype=bool)
    t = outcome_transitions(ref, cmp)
    assert t == {"both_right": 3, "fixed": 2, "broken": 1, "both_wrong": 2, "n": 8}
    with pytest.raises(ValueError):
        outcome_transitions(ref, cmp[:, :3])


def test_transitions_table_net_and_churn() -> None:
    defended = pd.DataFrame(
        {"defended": ["m_at10"], "clean": ["m"], "label": ["AT-10"], "seeds": [[1]]}
    )
    data = {("m", "clean"): [[1, 1, 0, 0]], ("m_at10", "clean"): [[1, 0, 1, 1]]}
    table = transitions_table(
        defended, ["clean"], lambda e, k, s: np.array(data[(e, k)], dtype=bool)
    )
    row = table.iloc[0]
    assert (row["fixed"], row["broken"], row["net"]) == (2, 1, 1)
    assert row["churn"] == pytest.approx(3 / 4)


def test_unk_stats() -> None:
    vocab = Vocab(["<pad>", "<unk>", "good", "movie", "such"], lowercase=True)
    pairs = [("good", "goVod"), ("movie", "such"), ("zzz", "zzzz")]
    s = unk_stats(pairs, vocab)
    assert s["n_words"] == 3
    assert s["orig_unk_rate"] == pytest.approx(1 / 3)
    assert s["pert_unk_rate"] == pytest.approx(2 / 3)
    assert s["pert_unk_given_orig_known"] == pytest.approx(1 / 2)  # goVod unk, such known
    assert unk_stats([], vocab)["pert_unk_rate"] is None


def test_subword_stats() -> None:
    pieces = {"good": ["good"], "goVod": ["go", "##v", "##od"], "fine": ["fine"], "fime": ["[UNK]"]}
    s = subword_stats([("good", "goVod"), ("fine", "fime")], pieces.__getitem__)
    assert s["orig_subwords_mean"] == 1.0
    assert s["pert_subwords_mean"] == 2.0
    assert s["pert_unk_rate"] == 0.5
    assert s["pert_single_piece_rate"] == 0.5


def test_fooled_rate_conditions_on_original_right() -> None:
    ex = pd.DataFrame(
        {"original_text": ["a", "b", "c"], "perturbed_text": ["A", "B", "C"], "label": [1, 1, 0]}
    )
    preds = {"a": 1, "b": 0, "c": 0, "A": 0, "B": 0, "C": 0}  # b wrong on the original: excluded
    out = fooled_rate(lambda texts: np.array([preds[t] for t in texts]), ex)
    assert out == {"n": 3, "n_original_right": 2, "n_fooled": 1, "fooled_rate": 0.5}
    assert fooled_rate(lambda t: np.array([]), ex.iloc[:0])["fooled_rate"] is None


def test_effort_table_delta() -> None:
    rob = pd.DataFrame(
        {
            "model": ["m", "m_at10"],
            "attack": ["tf", "tf"],
            "avg_pct_words_perturbed_mean": [10.0, 15.0],
            "avg_num_queries_mean": [50.0, 70.0],
            "avg_similarity_mean": [0.9, 0.8],
        }
    )
    defended = pd.DataFrame({"defended": ["m_at10"], "clean": ["m"], "label": ["AT-10"]})
    row = effort_table(defended, rob).iloc[0]
    assert row["delta_avg_pct_words_perturbed"] == 5.0
    assert row["delta_avg_num_queries"] == 20.0
    assert row["delta_avg_similarity"] == pytest.approx(-0.1)


def test_at_label_noise(tmp_path: Path) -> None:
    d = tmp_path / "adversarial" / "m" / "42"
    d.mkdir(parents=True)
    pd.DataFrame({"recipe": ["deepwordbug"] * 2 + ["textfooler"] * 4}).to_csv(
        d / "adversarial.csv", index=False
    )
    out = at_label_noise(
        tmp_path, pd.DataFrame({"clean": ["m"]}), {"deepwordbug": 1.0, "textfooler": 0.5}
    )
    by = out.set_index("recipe")["expected_mislabelled"]
    assert by["deepwordbug"] == 0.0 and by["textfooler"] == 2.0


def test_selected_train_loss_uses_best_step() -> None:
    m = {
        "train": {
            "best": {"step": 20},
            "history": [
                {"step": 10, "train_loss": 0.5},
                {"step": 20, "train_loss": 0.3},
                {"step": 30, "train_loss": 0.1},
            ],
        }
    }
    assert selected_train_loss(m) == 0.3
    assert selected_train_loss({"train": {"history": [{"val_accuracy": 0.8}]}}) is None


def test_capacity_hypothesis(tmp_path: Path) -> None:
    for exp, loss in (("m", 0.2), ("m_at10", 0.3)):
        d = tmp_path / exp / "1"
        d.mkdir(parents=True)
        d.joinpath("metrics.json").write_text(
            json.dumps(
                {
                    "num_parameters": 100,
                    "train": {"best": {"step": 1}, "history": [{"step": 1, "train_loss": loss}]},
                }
            )
        )
    defended = pd.DataFrame(
        {
            "defended": ["m_at10"],
            "clean": ["m"],
            "defense_type": ["adversarial"],
            "ratio": [0.1],
            "label": ["AT-10"],
            "seeds": [[1]],
        }
    )
    comp = pd.DataFrame(
        {
            "defended": ["m_at10"],
            "metric": ["clean"],
            "clean_acc": [0.8],
            "defended_acc": [0.78],
            "diff": [-0.02],
            "diff_lo": [-0.03],
            "diff_hi": [-0.01],
            "p_holm": [0.01],
            "significant": [True],
        }
    )
    row = capacity_hypothesis(defended, comp, tmp_path).iloc[0]
    assert row["num_parameters"] == 100
    assert row["cost_pp"] == pytest.approx(-2.0)
    assert row["train_loss_ratio"] == pytest.approx(1.5)


def test_defended_experiments_from_repo_configs() -> None:
    d = defended_experiments(REPO_ROOT / "configs")
    assert set(d["label"]) == {"AT-2.5", "AT-5", "AT-10", "EDA-10", "BT-10"}
    at = d[(d["clean"] == "distilbert_sst2") & (d["defense_type"] == "adversarial")]
    assert at["ratio"].tolist() == sorted(at["ratio"])


def test_check_not_degraded(tmp_path: Path) -> None:
    old = pd.DataFrame({"skipped": [False, False, True]})
    old.to_csv(tmp_path / "transfer.csv", index=False)
    check_not_degraded(tmp_path, {"transfer": old, "effort": pd.DataFrame({"a": [1]})})
    worse = pd.DataFrame({"skipped": [False, True, True]})
    with pytest.raises(RuntimeError, match="transfer"):
        check_not_degraded(tmp_path, {"transfer": worse})
    vocab = pd.DataFrame({"scope": ["successful attacks", "skipped: no local checkpoint"]})
    assert n_computed("vocab_hypothesis", vocab) == 1
    assert n_computed("effort", vocab) is None
