"""Tests for the error-analysis summary and (Phase 4) significance tests in src/evaluation.py."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.utils import REPO_ROOT
from src.evaluation import (
    add_asr_columns,
    add_valid_asr,
    error_analysis,
    labels_sha256,
    parse_labels,
    write_error_analysis,
)


def _sheet_and_key() -> tuple[pd.DataFrame, pd.DataFrame]:
    key = pd.DataFrame(
        {
            "id": ["L1", "L2", "L3", "L4", "L5"],
            "source": [
                "textfooler:m1",
                "textfooler:m1",
                "deepwordbug:m2",
                "backtranslation",
                "pwws:m2",
            ],
            "model": ["m1", "m1", "m2", None, "m2"],
            "attack": ["textfooler", "textfooler", "deepwordbug", None, "pwws"],
            "calibration_bin": [None, None, None, 0.8, None],
        }
    )
    sheet = pd.DataFrame(
        {
            "id": ["L1", "L2", "L3", "L4", "L5"],
            "label_preserved": ["Yes ", "no", "y", "unsure", "u"],
            "error_type": [
                "synonym_swap",
                "negation_flip; semantic_drift",
                "typo",
                "paraphrase",
                "semantic_drift",
            ],
        }
    )
    return sheet, key


def test_parse_labels_normalizes() -> None:
    sheet, key = _sheet_and_key()
    df = parse_labels(sheet, key)
    assert df["label_preserved"].tolist() == ["yes", "no", "yes", "unsure", "unsure"]
    assert df["error_type_main"].tolist() == [
        "synonym_swap",
        "negation_flip",
        "typo",
        "paraphrase",
        "semantic_drift",
    ]
    assert df.loc[df["id"] == "L4", "attack"].item() == "backtranslation"


@pytest.mark.parametrize(
    ("col", "value"),
    [
        ("label_preserved", ""),
        ("label_preserved", "maybe"),
        ("error_type", "typo;oops"),
        ("error_type", ""),
    ],
)
def test_parse_labels_rejects_bad_rows(col: str, value: str) -> None:
    sheet, key = _sheet_and_key()
    sheet.loc[0, col] = value
    with pytest.raises(ValueError, match="L1"):
        parse_labels(sheet, key)


def test_error_analysis_tables() -> None:
    sheet, key = _sheet_and_key()
    t = error_analysis(parse_labels(sheet, key))
    c = t["error_type_counts"].set_index(["attack", "error_type"])
    assert c.loc[("textfooler", "negation_flip"), "n_main"] == 1
    assert c.loc[("textfooler", "semantic_drift"), ["n_main", "n_any"]].tolist() == [0, 1]
    assert c.loc[("backtranslation", "paraphrase"), "n_main"] == 1
    p = t["preservation_by_model_attack"].set_index(["model", "attack"])
    assert p.loc[("m1", "textfooler"), ["n", "n_yes", "n_no"]].tolist() == [2, 1, 1]
    assert p.loc[("all", "all"), "n"] == 4  # calibration rows excluded
    assert p.loc[("all", "all"), "label_preserved_rate"] == 0.5
    assert p.loc[("m2", "all"), "n_unsure"] == 1


def test_labels_sha256_ignores_line_endings(tmp_path: Path) -> None:
    sheet, _ = _sheet_and_key()
    sheet.to_csv(tmp_path / "a.csv", index=False, lineterminator="\n")
    sheet.to_csv(tmp_path / "b.csv", index=False, lineterminator="\r\n")
    read = lambda p: pd.read_csv(p, keep_default_na=False, dtype=str)  # noqa: E731
    assert labels_sha256(read(tmp_path / "a.csv")) == labels_sha256(read(tmp_path / "b.csv"))
    changed = sheet.assign(label_preserved=["no"] * 5)
    assert labels_sha256(sheet.astype(str)) != labels_sha256(changed.astype(str))


def test_committed_error_analysis_is_current(tmp_path: Path) -> None:
    """The committed outputs must come from the committed labels (recompute and compare)."""
    src = REPO_ROOT / "results" / "labelling" / "sst2_seed42"
    for f in ("labelling.csv", "key.csv"):
        shutil.copy(src / f, tmp_path / f)
    out = write_error_analysis(tmp_path, REPO_ROOT / "configs" / "attacks.yaml")
    committed = json.loads((src / "error_analysis" / "summary.json").read_text(encoding="utf-8"))
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == committed
    assert committed["tau_selected"] == committed["tau_in_config"]
    for name in ("error_type_counts", "preservation_by_model_attack", "tau_calibration"):
        pd.testing.assert_frame_equal(
            pd.read_csv(out / f"{name}.csv"), pd.read_csv(src / "error_analysis" / f"{name}.csv")
        )


# --------------------------------------------------------------------------- significance
def test_paired_bootstrap_known_cases() -> None:
    from src.evaluation import paired_bootstrap

    rng = np.random.default_rng(0)
    a = (rng.random(1000) < 0.8).astype(float)
    same = paired_bootstrap(a, a, 2000, 0.95, np.random.default_rng(1))
    assert same["diff"] == same["diff_lo"] == same["diff_hi"] == 0.0 and same["p"] == 1.0
    assert same["lo_a"] < same["mean_a"] < same["hi_a"]

    b = a.copy()
    b[np.flatnonzero(a == 0)[:100]] = 1.0  # 100 of 1000 examples fixed: +0.10, never hurt
    r = paired_bootstrap(a, b, 2000, 0.95, np.random.default_rng(1))
    assert np.isclose(r["diff"], 0.1) and 0 < r["diff_lo"] < 0.1 < r["diff_hi"]
    assert r["p"] == 2 / 2001  # no resample on the far side of 0
    se = np.sqrt(0.1 * 0.9 / 1000)  # binomial SE of the discordant share
    assert abs((r["diff_hi"] - r["diff_lo"]) - 2 * 1.96 * se) < 0.006
    again = paired_bootstrap(a, b, 2000, 0.95, np.random.default_rng(1))
    assert again == r  # seeded
    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap(a, b[:-1], 10, 0.95, np.random.default_rng(0))


def test_mcnemar_exact_and_chi2() -> None:
    from scipy.stats import chi2

    from src.evaluation import mcnemar

    a = np.array([1] * 50 + [0] * 10, bool)
    b = np.array([1] * 50 + [1] * 10, bool)  # 10 discordant, all in favour of b
    r = mcnemar(a, b, exact_below=25)
    assert r["method"] == "exact" and r["n_b_only"] == 10 and r["n_a_only"] == 0
    assert np.isclose(r["p"], 2 * 0.5**10)
    a = np.array([1] * 10 + [0] * 30 + [1] * 5, bool)
    b = np.array([0] * 10 + [1] * 30 + [1] * 5, bool)  # 10 vs 30 discordant
    r = mcnemar(a, b, exact_below=25)
    assert r["method"] == "chi2_cc" and np.isclose(r["p"], chi2.sf(19**2 / 40, 1))
    assert mcnemar(a, a, 25) == {"n_a_only": 0, "n_b_only": 0, "p": 1.0, "method": "no_discordant"}


def test_holm() -> None:
    from src.evaluation import holm

    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm([0.5, 0.9]), [1.0, 1.0])


def test_defense_report_primary_and_secondary() -> None:
    from src.evaluation import defense_report

    rng = np.random.default_rng(0)
    clean = rng.random((3, 400)) < 0.6
    better = clean.copy()
    better[:, :120] = True  # defended fixes the first 120 examples in every seed
    data = {"m": clean, "m_def": better, "m_same": clean}

    def load(exp: str, metric: str, seeds):  # type: ignore[no-untyped-def]
        if metric == "pwws" and exp == "m_same":
            raise FileNotFoundError(2, "missing", f"{exp}/{metric}")
        return data[exp]

    table, missing = defense_report(
        [("m_def", "m", [42, 43, 44]), ("m_same", "m", [42, 43, 44])],
        ["pwws"],
        load,
        2000,
        0.95,
        0.05,
        0,
        25,
    )
    assert missing == ["m_same vs m / pwws: m_same/pwws"]
    assert len(table) == 3 and (table["p_holm"] >= table["p_bootstrap"]).all()
    win = table[(table["defended"] == "m_def") & (table["metric"] == "clean")].iloc[0]
    assert win["diff"] > 0 and win["significant"] and win["mcnemar_consistent"] == "3/3"
    null = table[table["defended"] == "m_same"].iloc[0]
    assert null["diff"] == 0 and not null["significant"] and null["mcnemar_consistent"] == "0/3"
    assert null["p_holm"] == 1.0


def test_add_asr_columns_joins_both_sides() -> None:
    table = pd.DataFrame(
        {"defended": ["m_at", "m_at"], "clean": ["m", "m"], "metric": ["clean", "textfooler"]}
    )
    rob = pd.DataFrame(
        {
            "model": ["m", "m_at", "other"],
            "attack": ["textfooler"] * 3,
            "attack_success_rate_mean": [0.9, 0.6, 0.1],
            "valid_attack_success_rate_mean": [0.54, 0.36, 0.06],
        }
    )
    out = add_asr_columns(table, rob)
    assert len(out) == 2  # no row duplication from the join
    tf = out[out.metric == "textfooler"].iloc[0]
    assert (tf.clean_asr, tf.defended_asr) == (0.9, 0.6)
    assert (tf.clean_valid_asr, tf.defended_valid_asr) == (0.54, 0.36)
    assert out[out.metric == "clean"][["clean_asr", "defended_valid_asr"]].isna().all().all()


def test_add_valid_asr_per_run() -> None:
    runs = pd.DataFrame(
        {
            "model": ["m", "m"],
            "attack": ["tf", "bt"],
            "attack_success_rate": [0.8, 0.2],
            "accuracy_under_attack": [0.1, 0.6],
        }
    )
    out = add_valid_asr(runs, {"tf": 0.5})
    cols = list(out.columns)
    assert cols[cols.index("attack_success_rate") + 1 : cols.index("attack_success_rate") + 3] == [
        "label_preservation_rate",
        "valid_attack_success_rate",
    ]
    assert out["valid_attack_success_rate"].iloc[0] == pytest.approx(0.4)
    assert np.isnan(out["valid_attack_success_rate"].iloc[1])
    assert add_valid_asr(runs, None) is runs


def test_wilson_interval() -> None:
    from src.evaluation import wilson_interval

    lo, hi = wilson_interval(20, 34, 0.95)
    assert round(lo, 3) == 0.422 and round(hi, 3) == 0.736
    lo, hi = wilson_interval(33, 33, 0.95)  # k == n: upper bound 1, lower bound below 1
    assert hi == 1.0 and 0.85 < lo < 0.95
    assert wilson_interval(0, 5, 0.95)[0] == 0.0
    assert all(np.isnan(v) for v in wilson_interval(0, 0, 0.95))
    with pytest.raises(ValueError):
        wilson_interval(4, 3, 0.95)
    with pytest.raises(ValueError):
        wilson_interval(1, 3, 1.5)
