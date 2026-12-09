"""Tests for src/defenses.py (toy data, offline: DeepWordBug on a TF-IDF model, stub translator)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.utils import REPO_ROOT, load_attack_config, load_defense_config
from src.attacks import build_attack
from src.defenses import (
    apply_defense,
    build_bt_pool,
    n_added,
    nested_subset,
    recipe_shares,
    recipe_stream,
    run_adversarial,
    run_bt_pool,
    run_eda,
    source_pool,
)
from src.inference import load_classifier
from src.training import run_training
from tests.conftest import make_config

ASUITE = load_attack_config(REPO_ROOT / "configs" / "attacks.yaml")
DSUITE = load_defense_config(REPO_ROOT / "configs" / "defenses.yaml")
RECIPES = DSUITE.adversarial.recipes  # [deepwordbug, textfooler]


def toy_suite(size: int = 60, pool_ratio: float = 0.02) -> object:
    """Defense settings scaled to the 400-row toy train split (phrases of 3-9 words)."""
    return dataclasses.replace(
        DSUITE,
        source=dataclasses.replace(DSUITE.source, min_words=3, size=size),
        pool_ratio=pool_ratio,
    )


def stub_translator(texts: list[str], src: str, tgt: str) -> list[list[str]]:
    """en -> pivot tags the text; pivot -> en strips the tag and swaps 'movie' for 'film'."""
    if src == "en":
        return [[f"[{tgt}] {t}"] for t in texts]
    return [[t.split("] ", 1)[1].replace("movie", "film")] for t in texts]


def test_source_pool_filters_shuffles_and_is_stable(toy_splits) -> None:  # type: ignore[no-untyped-def]
    train = toy_splits["train"]
    cfg = dataclasses.replace(DSUITE.source, min_words=5, size=50)
    pool = source_pool(train, cfg)
    assert len(pool) == 50 and pool["source_pos"].tolist() == list(range(50))
    assert (pool["text"].str.split().str.len() >= 5).all()
    pd.testing.assert_frame_equal(pool, source_pool(train, cfg))
    assert pool["orig_idx"].tolist() != sorted(pool["orig_idx"])  # shuffled
    row = train.set_index("orig_idx").loc[pool["orig_idx"].iloc[0]]
    assert row["text"] == pool["text"].iloc[0] and row["label"] == pool["label"].iloc[0]


def test_shares_and_streams() -> None:
    assert recipe_shares(7, ["a", "b"]) == {"a": 4, "b": 3}
    assert n_added(66977, 0.10) == 6698 and n_added(66977, 0.025) == 1674
    pool = pd.DataFrame({"source_pos": range(9)})
    a, b = (recipe_stream(pool, ["a", "b"], r)["source_pos"].tolist() for r in ("a", "b"))
    assert a == [0, 2, 4, 6, 8] and b == [1, 3, 5, 7]


def test_nested_subset_is_nested_and_balanced() -> None:
    adv = pd.DataFrame({"source_pos": range(40), "recipe": ["deepwordbug", "textfooler"] * 20})
    sets = {k: set(nested_subset(adv, k, RECIPES, 42)["source_pos"]) for k in (4, 10, 20, 40)}
    assert sets[4] <= sets[10] <= sets[20] <= sets[40] and len(sets[40]) == 40
    sub = nested_subset(adv, 10, RECIPES, 42)
    assert sub["recipe"].value_counts().to_dict() == {"deepwordbug": 5, "textfooler": 5}
    assert set(nested_subset(adv, 10, RECIPES, 7)["source_pos"]) != sets[10]  # seed matters
    short = nested_subset(adv[adv["recipe"] == "deepwordbug"], 10, RECIPES, 42)
    assert len(short) == 5  # textfooler shortfall: fewer than requested, never padded


@pytest.fixture(scope="module")
def toy_clf(toy_splits, tmp_path_factory):  # type: ignore[no-untyped-def]
    tmp = tmp_path_factory.mktemp("def_model")
    cfg = make_config(tmp, "tfidf_logreg_sst2.yaml", {"model": {"tfidf": {"min_df": 1}}})
    run_training(cfg, 0, tmp / "res", tmp / "ckpt", device="cpu", splits=toy_splits)
    return load_classifier(tmp / "ckpt")


def _adv(clf, train, out: Path, suite=None, **kw):  # type: ignore[no-untyped-def]
    dwb = ASUITE.recipe("deepwordbug")
    return run_adversarial(
        clf,
        train,
        "toy",
        0,
        "sha",
        out,
        suite or toy_suite(),
        ASUITE,
        attack_factory=lambda r: build_attack(clf, dwb, ASUITE),  # DWB stands in for both
        **kw,
    )


def test_adversarial_generation_resumes_and_pins(toy_clf, toy_splits, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    train = toy_splits["train"]
    full = _adv(toy_clf, train, tmp_path / "full")
    assert full is not None
    adv = pd.read_csv(tmp_path / "full" / "adversarial.csv", keep_default_na=False)
    targets = full["run"]["targets"]
    assert targets == {"deepwordbug": 4, "textfooler": 4}  # 2% of 400, equal shares
    assert adv["recipe"].value_counts().to_dict() == targets
    assert (adv["text"] != adv["original_text"]).all()
    assert adv["source_pos"].is_unique  # one example per phrase
    pool = source_pool(train, toy_suite().source)
    gold = pool.set_index("source_pos").loc[adv["source_pos"], "label"].to_numpy()
    assert (adv["label"].to_numpy() == gold).all()  # gold labels, not model predictions
    stream = set(recipe_stream(pool, RECIPES, "textfooler")["source_pos"])
    assert set(adv.loc[adv["recipe"] == "textfooler", "source_pos"]) <= stream
    assert not list((tmp_path / "full").glob("*.partial.jsonl"))

    # Interrupted + resumed == uninterrupted (DeepWordBug's random edits included).
    assert _adv(toy_clf, train, tmp_path / "res", max_new=2) is None
    resumed = _adv(toy_clf, train, tmp_path / "res")
    b = pd.read_csv(tmp_path / "res" / "adversarial.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(adv, b)
    assert resumed["adversarial_sha256"] == full["adversarial_sha256"]

    assert _adv(toy_clf, train, tmp_path / "full") == full  # finished: reused, not redone
    with pytest.raises(RuntimeError, match="different definition"):
        _adv(toy_clf, train, tmp_path / "full", suite=toy_suite(pool_ratio=0.03))


def _write_adv(root: Path, n: int = 20) -> pd.DataFrame:
    """A hand-made adversarial pool for (toy_base, seed 0)."""
    d = root / "adversarial" / "toy_base" / "0"
    d.mkdir(parents=True)
    adv = pd.DataFrame(
        {
            "source_pos": range(n),
            "orig_idx": range(100, 100 + n),
            "recipe": RECIPES * (n // 2),
            "text": [f"adv text {i}" for i in range(n)],
            "label": [i % 2 for i in range(n)],
            "original_text": [f"a movie text {i}" for i in range(n)],
            "n_words_changed": 1,
            "pct_words_perturbed": 25.0,
        }
    )
    adv.to_csv(d / "adversarial.csv", index=False)
    (d / "manifest.json").write_text(json.dumps({"adversarial_sha256": "x"}), encoding="utf-8")
    return adv


def test_eda_uses_the_adversarial_originals(tmp_path: Path) -> None:
    adv = _write_adv(tmp_path)
    adv_dir, out = tmp_path / "adversarial" / "toy_base" / "0", tmp_path / "eda" / "toy_base" / "0"
    m = run_eda(adv_dir, out, DSUITE.eda, 0, augment=lambda t: [t.upper()])
    eda = pd.read_csv(out / "eda.csv", keep_default_na=False)
    assert eda["source_pos"].tolist() == adv["source_pos"].tolist()
    assert eda["text"].tolist() == [t.upper() for t in adv["original_text"]]
    assert (eda["label"] == adv["label"]).all() and m["n_unchanged"] == 0
    assert run_eda(adv_dir, out, DSUITE.eda, 0, augment=lambda t: []) == m  # reused
    with pytest.raises(RuntimeError, match="archive"):
        run_eda(adv_dir, out, DSUITE.eda, 1)
    with pytest.raises(FileNotFoundError, match="adversarial"):
        run_eda(tmp_path / "nope", tmp_path / "x", DSUITE.eda, 0)


def test_bt_pool(toy_splits, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    pool = pd.DataFrame(
        {
            "source_pos": [0, 1, 2],
            "orig_idx": [5, 6, 7],
            "text": ["a movie .", "it 's good", "x"],
            "label": [1, 0, 1],
        }
    )
    out = build_bt_pool(pool, stub_translator, ["fr", "de"], 0)
    assert out["text"].tolist() == ["a film .", "it 's good", "x"]
    assert out["unchanged"].tolist() == [False, True, True]
    assert set(out["pivot"]) <= {"fr", "de"} and (out["label"] == pool["label"]).all()

    suite = toy_suite()
    m = run_bt_pool(toy_splits["train"], tmp_path, suite, ASUITE, translator=stub_translator)
    assert m["n"] == suite.source.size and (tmp_path / "backtranslation_pool.parquet").exists()
    assert run_bt_pool(toy_splits["train"], tmp_path, suite, ASUITE, translator=None) == m
    with pytest.raises(RuntimeError, match="another source pool"):
        run_bt_pool(toy_splits["train"], tmp_path, toy_suite(size=30), ASUITE, stub_translator)


def _defended(tmp_path: Path, kind: str, ratio: float):  # type: ignore[no-untyped-def]
    return make_config(
        tmp_path,
        "tfidf_logreg_sst2.yaml",
        {
            "experiment_name": f"toy_{kind}",
            "model": {"tfidf": {"min_df": 1}},
            "data": {"processed_dir": str(tmp_path / "processed")},
            "defense": {"type": kind, "ratio": ratio, "base_experiment": "toy_base"},
        },
    )


def test_apply_defense_all_types(toy_splits, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    root = tmp_path / "processed" / "sst2" / "defenses"
    adv = _write_adv(root, n=40)
    splits = dict(toy_splits)
    splits["test"] = pd.concat(  # one adversarial text also appears in test: must be dropped
        [
            toy_splits["test"],
            pd.DataFrame({"orig_idx": [999], "text": ["adv text 0"], "label": [1]}),
        ]
    )
    n_train = len(toy_splits["train"])  # 400 -> 5% = 20 examples
    out, info = apply_defense(_defended(tmp_path, "adversarial", 0.05), 0, splits, DSUITE)
    chosen = set(nested_subset(adv, 20, RECIPES, DSUITE.subset_seed)["source_pos"])
    assert info["n_requested"] == 20 and info["per_recipe"] == {"deepwordbug": 10, "textfooler": 10}
    assert info["n_added"] == 20 - info["n_dropped_heldout"]
    assert len(out["train"]) == n_train + info["n_added"]
    assert out["val"] is splits["val"] and len(toy_splits["train"]) == n_train  # input untouched
    assert ("adv text 0" in set(out["train"]["text"])) is False
    assert info["n_dropped_heldout"] == int(0 in chosen)

    run_eda(
        root / "adversarial" / "toy_base" / "0",
        root / "eda" / "toy_base" / "0",
        DSUITE.eda,
        0,
        augment=lambda t: [t + " !"],
    )
    _, eda_info = apply_defense(_defended(tmp_path, "eda", 0.05), 0, splits, DSUITE)
    pool = pd.DataFrame(
        {
            "source_pos": range(40),
            "orig_idx": range(100, 140),
            "pivot": "fr",
            "text": [f"bt {i}" for i in range(40)],
            "label": [i % 2 for i in range(40)],
            "unchanged": False,
        }
    )
    pool.to_parquet(root / "backtranslation_pool.parquet", index=False)
    out_bt, bt_info = apply_defense(_defended(tmp_path, "backtranslation", 0.05), 0, splits, DSUITE)
    added_bt = set(out_bt["train"]["text"].iloc[n_train:])
    assert added_bt == {f"bt {i}" for i in chosen}  # the same originals as adversarial training
    assert eda_info["n_added"] == bt_info["n_added"] == 20
    assert info["additions_sha256"] != bt_info["additions_sha256"]

    with pytest.raises(FileNotFoundError, match="src.defenses adversarial"):
        apply_defense(_defended(tmp_path, "adversarial", 0.05), 1, splits, DSUITE)


def test_defended_training_logs_defense(toy_splits, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    root = tmp_path / "processed" / "sst2" / "defenses"
    _write_adv(root, n=40)
    cfg = _defended(tmp_path, "adversarial", 0.05)
    m = run_training(cfg, 0, tmp_path / "res", tmp_path / "ckpt", device="cpu", splits=toy_splits)
    assert m["defense"]["type"] == "adversarial" and m["defense"]["n_added"] == 20
    assert m["defense"]["train_clean_sha256"] != m["data_sha256"]["train"]


def test_defense_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="defense.type"):
        _defended(tmp_path, "dropout", 0.1)
    with pytest.raises(ValueError, match="ratio"):
        _defended(tmp_path, "eda", 1.5)
    with pytest.raises(ValueError, match="adversarial_training"):
        make_config(tmp_path, "bilstm_sst2.yaml", {"training": {"adversarial_training": True}})
    assert np.isclose(load_defense_config(REPO_ROOT / "configs" / "defenses.yaml").pool_ratio, 0.1)
