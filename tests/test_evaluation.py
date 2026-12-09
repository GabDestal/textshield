"""Tests for the error-analysis summary and (Phase 4) significance tests in src/evaluation.py."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from models.utils import REPO_ROOT
from src.evaluation import error_analysis, labels_sha256, parse_labels, write_error_analysis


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
