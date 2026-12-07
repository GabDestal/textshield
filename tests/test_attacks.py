"""Attack loop (resume, time limit, budget, records) and robustness metrics, offline.

DeepWordBug needs no downloaded resources, so it runs here end to end on a toy TF-IDF model.
TextFooler/PWWS only differ in the recipe class (covered by a slow test on real checkpoints).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.utils import REPO_ROOT, AttackSuiteConfig, load_attack_config
from src.attacks import (
    PARTIAL_FILE,
    _read_partial,
    build_attack,
    example_seed,
    run_attack,
)
from src.evaluation import attack_metrics, collect_attack_runs, robustness_table
from src.inference import TextClassifier, load_classifier
from src.training import run_training
from tests.conftest import make_config

SUITE = load_attack_config(REPO_ROOT / "configs" / "attacks.yaml")
DWB = SUITE.recipe("deepwordbug")


def fake_similarity(a: list[str], b: list[str]) -> np.ndarray:
    """Deterministic stand-in for sentence-transformers (offline)."""
    return np.array(
        [
            len(set(x.split()) & set(y.split())) / len(set(x.split()))
            for x, y in zip(a, b, strict=True)
        ]
    )


@pytest.fixture(scope="module")
def toy_model(
    toy_splits: dict[str, pd.DataFrame], tmp_path_factory: pytest.TempPathFactory
) -> TextClassifier:
    tmp = tmp_path_factory.mktemp("attack_model")
    cfg = make_config(tmp, "tfidf_logreg_sst2.yaml", {"model": {"tfidf": {"min_df": 1}}})
    run_training(cfg, 0, tmp / "res", tmp / "ckpt", device="cpu", splits=toy_splits)
    return load_classifier(tmp / "ckpt")


@pytest.fixture(scope="module")
def subset(toy_splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    test = toy_splits["test"].head(12).copy()
    test.loc[test.index[0], "label"] = 1 - test.loc[test.index[0], "label"]  # force a skip
    return test.assign(test_idx=range(12))[["test_idx", "text", "label"]].reset_index(drop=True)


def _run(model, subset, out_dir: Path, suite: AttackSuiteConfig = SUITE, **kw):  # type: ignore[no-untyped-def]
    info = {"model": "toy", "attack": "deepwordbug", "seed": 0, "query_budget": suite.query_budget}
    return run_attack(model, subset, DWB, suite, 0, out_dir, info, fake_similarity, **kw)


def test_full_run_writes_examples_and_metrics(toy_model, subset, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    out = _run(toy_model, subset, tmp_path / "r")
    assert out is not None
    df = pd.read_csv(tmp_path / "r" / "examples.csv", keep_default_na=False)
    assert len(df) == 12 and list(df["subset_idx"]) == list(range(12))
    assert not (tmp_path / "r" / PARTIAL_FILE).exists()
    m = out["metrics"]
    assert m["n_skipped"] >= 1  # the flipped label is an "already wrong" example
    assert m["n_successful"] >= 1  # typos on the single sentiment word fool TF-IDF
    succ = df[df["result"] == "successful"].iloc[0]
    assert succ["pert_pred"] != succ["label"] and succ["orig_pred"] == succ["label"]
    assert " -> " in succ["words_changed"] and succ["n_words_changed"] >= 1
    assert succ["original_text"] != succ["perturbed_text"]
    skipped = df[df["result"] == "skipped"]
    assert (skipped["perturbed_text"] == "").all() and (
        skipped["orig_pred"] != skipped["label"]
    ).all()
    saved = json.loads((tmp_path / "r" / "metrics.json").read_text())
    assert saved["metrics"] == m and saved["hardware"]["cpu"]

    # Finished runs are reused, never recomputed or overwritten.
    assert _run(toy_model, subset, tmp_path / "r")["metrics"] == m


def test_resume_equals_uninterrupted(toy_model, subset, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    full = _run(toy_model, subset, tmp_path / "full")
    assert _run(toy_model, subset, tmp_path / "res", max_new=5) is None
    assert len(_read_partial(tmp_path / "res" / PARTIAL_FILE)) == 5
    resumed = _run(toy_model, subset, tmp_path / "res")
    assert resumed["metrics"] == full["metrics"]
    a = pd.read_csv(tmp_path / "full" / "examples.csv").drop(columns="time_s")
    b = pd.read_csv(tmp_path / "res" / "examples.csv").drop(columns="time_s")
    pd.testing.assert_frame_equal(a, b)  # incl. DeepWordBug's random character edits


def test_time_limit_stops_and_resumes(toy_model, subset, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    tiny = dataclasses.replace(SUITE, time_limit_s=1e-9)
    assert _run(toy_model, subset, tmp_path / "r", suite=tiny) is None
    assert not (tmp_path / "r" / "metrics.json").exists()
    assert _run(toy_model, subset, tmp_path / "r") is not None


def test_changed_run_definition_is_refused(toy_model, subset, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _run(toy_model, subset, tmp_path / "r", max_new=2)
    other = dataclasses.replace(SUITE, query_budget=7)
    with pytest.raises(RuntimeError, match="query_budget"):
        _run(toy_model, subset, tmp_path / "r", suite=other)


def test_truncated_partial_line_is_ignored(tmp_path: Path) -> None:
    p = tmp_path / PARTIAL_FILE
    p.write_text('{"subset_idx": 0}\n{"subset_idx": 1}\n{"subset_', encoding="utf-8")
    assert [r["subset_idx"] for r in _read_partial(p)] == [0, 1]
    p.write_text('{"subset_\n{"subset_idx": 1}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        _read_partial(p)


def test_query_budget_applied_and_flagged(toy_model, subset, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    tiny = dataclasses.replace(SUITE, query_budget=2)
    assert build_attack(toy_model, DWB, tiny).goal_function.query_budget == 2
    out = _run(toy_model, subset, tmp_path / "r", suite=tiny)
    df = pd.read_csv(tmp_path / "r" / "examples.csv")
    attacked = df[df["result"] != "skipped"]
    assert (attacked["num_queries"] <= 2).all()
    assert out["metrics"]["n_failed_budget_exhausted"] == (attacked["result"] == "failed").sum() > 0


def test_example_seed_independent_and_distinct() -> None:
    assert example_seed(42, 1) == example_seed(42, 1)
    seeds = {example_seed(s, i) for s in (42, 43, 44) for i in range(500)}
    assert len(seeds) == 1500


def _records() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "result": ["successful", "successful", "failed", "skipped"],
            "num_queries": [10, 30, 2000, 1],
            "pct_words_perturbed": [10.0, 30.0, 50.0, 0.0],
            "budget_exhausted": [False, False, True, False],
            "similarity": [0.9, 0.7, np.nan, np.nan],
        }
    )


def test_attack_metrics_definitions() -> None:
    m = attack_metrics(_records())
    assert m["n"] == 4 and m["n_skipped"] == 1
    assert m["clean_accuracy"] == 0.75
    assert m["attack_success_rate"] == pytest.approx(2 / 3)
    assert m["accuracy_under_attack"] == 0.25  # only the failed attack stays correct
    assert m["avg_pct_words_perturbed"] == 20.0  # successful only
    assert m["avg_num_queries"] == pytest.approx(2040 / 3)  # skipped excluded
    assert m["avg_similarity"] == pytest.approx(0.8)
    assert m["n_failed_budget_exhausted"] == 1
    # Accuracy identities hold by construction.
    assert m["accuracy_under_attack"] == pytest.approx(
        m["clean_accuracy"] * (1 - m["attack_success_rate"])
    )


def test_attack_metrics_rejects_unknown_result() -> None:
    bad = _records().assign(result=["successful", "maximized", "failed", "skipped"])
    with pytest.raises(ValueError):
        attack_metrics(bad)


def test_robustness_table_mean_std(tmp_path: Path) -> None:
    for seed, acc in [(1, 0.2), (2, 0.4)]:
        d = tmp_path / "m" / "pwws" / str(seed)
        d.mkdir(parents=True)
        metrics = attack_metrics(_records()) | {"accuracy_under_attack": acc}
        run = {"query_budget": 2000, "attack_subset_sha256": "x"}
        (d / "metrics.json").write_text(
            json.dumps(
                {"model": "m", "attack": "pwws", "seed": seed, "metrics": metrics, "run": run}
            )
        )
    table = robustness_table(collect_attack_runs(tmp_path))
    row = table.iloc[0]
    assert row["n_seeds"] == 2
    assert row["accuracy_under_attack_mean"] == pytest.approx(0.3)
    assert row["accuracy_under_attack_std"] == pytest.approx(np.std([0.2, 0.4], ddof=1))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["textfooler", "pwws"])
def test_real_recipes_on_real_checkpoint(name: str, tmp_path: Path) -> None:
    """Needs checkpoints/tfidf_logreg_sst2/42 and downloaded TextAttack resources."""
    ckpt = REPO_ROOT / "checkpoints" / "tfidf_logreg_sst2" / "42"
    if not ckpt.exists():
        pytest.skip("no trained TF-IDF checkpoint")
    clf = load_classifier(ckpt)
    rows = pd.DataFrame(
        {
            "test_idx": [0, 1],
            "text": ["a great , moving film .", "dull and lifeless ."],
            "label": [1, 0],
        }
    )
    info = {"model": "tfidf", "attack": name, "seed": 42}
    out = run_attack(clf, rows, SUITE.recipe(name), SUITE, 42, tmp_path, info, fake_similarity)
    assert out is not None and out["metrics"]["n"] == 2


def test_clean_check_tolerates_only_near_ties() -> None:
    from src.attacks import clean_check

    probs = np.array([[0.9, 0.1], [0.4999, 0.5001], [0.2, 0.8]])
    labels = np.array([0, 1, 1])
    # Row 1 is a near-tie: TextAttack skipped it (wrong) while we call it correct -> tolerated.
    out = clean_check(probs, labels, np.array([True, False, True]), tie_tolerance=1e-3)
    assert out == {"direct_accuracy": 1.0, "n_disagreements": 1}
    with pytest.raises(RuntimeError, match="clear-cut"):
        clean_check(probs, labels, np.array([False, True, True]), tie_tolerance=1e-3)


def test_run_plan_is_seed_major(tmp_path: Path) -> None:
    from src.attacks import run_plan

    a = make_config(tmp_path, "tfidf_logreg_sst2.yaml")
    b = make_config(tmp_path, "bilstm_sst2.yaml")
    plan = [(s, c.experiment_name, n) for s, c, n in run_plan([a, b], None, ["pwws", "textfooler"])]
    assert plan[:4] == [
        (42, "tfidf_logreg_sst2", "pwws"),
        (42, "tfidf_logreg_sst2", "textfooler"),
        (42, "bilstm_sst2", "pwws"),
        (42, "bilstm_sst2", "textfooler"),
    ]
    assert [s for s, _, _ in plan] == [42] * 4 + [43] * 4 + [44] * 4
    odd = make_config(tmp_path, "bilstm_sst2.yaml", {"seeds": [1, 2, 3]})
    with pytest.raises(ValueError, match="disagree"):
        run_plan([a, odd], None, None)
    assert {s for s, _, _ in run_plan([a, odd], [7], None)} == {7}


def test_run_all_continues_after_a_failed_run(tmp_path: Path) -> None:
    from src.attacks import run_all, run_plan

    a = make_config(tmp_path, "tfidf_logreg_sst2.yaml")
    plan = run_plan([a], [42, 43], ["deepwordbug", "textfooler", "pwws"])
    ran = []

    def run_one(seed: int, cfg: object, name: str) -> None:
        if name == "textfooler" and seed == 42:
            raise OSError("USE download failed")
        ran.append((seed, name))

    failed = run_all(plan, run_one)
    assert failed == ["tfidf_logreg_sst2/textfooler/42"]
    assert len(ran) == len(plan) - 1  # every other run still happened, in plan order
    assert ran[1] == (42, "pwws")


def test_ensure_nltk_resources_downloads_only_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import nltk

    from src.attacks import ensure_nltk_resources

    present = {"taggers/a"}

    def find(path: str) -> str:
        if path not in present:
            raise LookupError(path)
        return path

    calls = []
    monkeypatch.setattr(nltk.data, "find", find)
    monkeypatch.setattr(nltk, "download", lambda pkg, quiet: calls.append(pkg) or True)
    assert ensure_nltk_resources([("taggers/a", "a"), ("taggers/b", "b")]) == ["b"]
    assert calls == ["b"]
    monkeypatch.setattr(nltk, "download", lambda pkg, quiet: False)  # offline
    with pytest.raises(RuntimeError, match="'b'"):
        ensure_nltk_resources([("taggers/b", "b")])


def test_keep_tensorflow_on_cpu() -> None:
    tf = pytest.importorskip("tensorflow")
    from src.attacks import keep_tensorflow_on_cpu

    keep_tensorflow_on_cpu()
    assert tf.config.get_visible_devices("GPU") == []
    assert tf.reduce_sum(tf.ones(3)).numpy() == 3  # TensorFlow still works, on CPU


def test_check_comparable_rejects_mixed_budgets() -> None:
    from src.evaluation import check_comparable

    ok = pd.DataFrame({"query_budget": [2000, 2000], "attack_subset_sha256": ["a", "a"]})
    check_comparable(ok)
    with pytest.raises(ValueError, match="query_budget"):
        check_comparable(ok.assign(query_budget=[2000, 100]))
    with pytest.raises(ValueError, match="attack_subset"):
        check_comparable(ok.assign(attack_subset_sha256=["a", "b"]))
