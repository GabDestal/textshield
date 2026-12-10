"""Tests for src/report.py: formatting helpers, figures and numbers.md on committed results."""

from __future__ import annotations

from pathlib import Path

import pytest

from models.utils import REPO_ROOT, load_analysis_config
from src.report import FIGURES, Results, _style, ci, fmt, hp, md_table, pm, section, write_numbers


def test_fmt_and_helpers() -> None:
    assert fmt(None) == "—"
    assert fmt(float("nan")) == "—"
    assert fmt(1234) == "1,234"
    assert fmt(0.1234, 1, 100) == "12.3"
    assert fmt(0.02, 1, 100, signed=True) == "+2.0"
    assert fmt(True) == "yes"
    assert pm(0.5, 0.01) == "50.0 ± 1.0"
    assert pm(None, None) == "—"
    assert ci(-0.01, 0.02, signed=True) == "[-1.0, +2.0]"


def test_hp_is_exact() -> None:
    assert hp(2e-05) == "2e-05"
    assert hp(1234) == "1234"
    assert hp(False) == "no"
    assert hp(None) == "—"


def test_md_table_and_section() -> None:
    t = md_table([{"a": 1, "b": "x|y"}])
    assert t.splitlines() == ["| a | b |", "|---|---|", "| 1 | x/y |"]
    assert md_table([]) == "_(no rows)_"
    s = section("T", "body", ["results/x.csv"])
    assert s.startswith("## T\n\nSource: `results/x.csv`")


@pytest.mark.skipif(
    not (REPO_ROOT / "results/analysis/sst2/transfer.csv").exists(),
    reason="needs `python -m src.analysis` outputs",
)
def test_report_builds_from_committed_results(tmp_path: Path) -> None:
    cfg = load_analysis_config(REPO_ROOT / "configs/analysis.yaml")
    r = Results(cfg, REPO_ROOT)
    _style(cfg.report)
    figs = [fn(r, tmp_path) for fn in FIGURES]
    assert all(f.exists() and f.stat().st_size > 10_000 for f in figs)
    text = write_numbers(r, tmp_path / "numbers.md", figs).read_text("utf-8")
    for n in range(1, 12):
        assert f"\n## {n}. " in text
    assert text.count("Source: ") == 10
    assert "valid ASR" in text
