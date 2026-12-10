"""Tests for models/utils.py."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from models.utils import (
    REPO_ROOT,
    ExperimentConfig,
    checkpoint_sha256,
    dir_size_bytes,
    get_device,
    load_analysis_config,
    load_attack_config,
    load_config,
    load_raw_config,
    override_config,
    resolve_path,
    save_json,
    set_seed,
)

CONFIGS = REPO_ROOT / "configs"
MODEL_CONFIGS = sorted(
    p
    for p in CONFIGS.glob("*.yaml")
    if not p.name.startswith(("base_", "smoke_"))
    and p.name not in ("attacks.yaml", "defenses.yaml", "demo.yaml")
)
# Suite-level configs (not experiments), kept out of the list above.
MODEL_CONFIGS = [p for p in MODEL_CONFIGS if p.name not in ("analysis.yaml", "hub.yaml")]


def _draw() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_set_seed_reproducible() -> None:
    set_seed(7)
    a = _draw()
    set_seed(7)
    b = _draw()
    set_seed(8)
    c = _draw()
    assert a == b
    assert a != c


@pytest.mark.parametrize("path", MODEL_CONFIGS, ids=lambda p: p.name)
def test_all_repo_configs_load(path: Path) -> None:
    cfg = load_config(path)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.experiment_name == path.stem  # results dir name matches config file
    assert len(cfg.seeds) == 3


def test_inherit_merges_base() -> None:
    raw = load_raw_config(CONFIGS / "distilbert_sst2.yaml")
    assert "inherit" not in raw
    assert raw["data"]["dataset"] == "sst2"  # from base
    assert raw["model"]["type"] == "hf"  # from child


def _write(tmp_path: Path, raw: dict) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def _raw() -> dict:
    return load_raw_config(CONFIGS / "distilbert_sst2.yaml")


def test_load_config_rejects_unknown_key(tmp_path: Path) -> None:
    raw = _raw()
    raw["training"]["learnig_rate"] = 1e-3  # typo
    with pytest.raises(KeyError, match="training.learnig_rate"):
        load_config(_write(tmp_path, raw))


def test_load_config_rejects_missing_key(tmp_path: Path) -> None:
    raw = _raw()
    del raw["data"]["split_seed"]
    with pytest.raises(KeyError, match="data.split_seed"):
        load_config(_write(tmp_path, raw))


def test_load_config_type_checks(tmp_path: Path) -> None:
    raw = _raw()
    raw["training"]["epochs"] = "three"
    with pytest.raises(TypeError, match="training.epochs"):
        load_config(_write(tmp_path, raw))


def test_load_config_int_for_float_ok(tmp_path: Path) -> None:
    raw = _raw()
    raw["training"]["weight_decay"] = 0
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.training is not None
    assert cfg.training.weight_decay == 0.0
    assert isinstance(cfg.training.weight_decay, float)


def test_validate_requires_sections(tmp_path: Path) -> None:
    raw = _raw()
    raw["model"]["type"] = "bilstm"  # no model.bilstm section
    with pytest.raises(ValueError, match="model.bilstm"):
        load_config(_write(tmp_path, raw))
    raw["model"]["type"] = "svm"
    with pytest.raises(ValueError, match="model.type"):
        load_config(_write(tmp_path, raw))


def test_validate_tuning_param(tmp_path: Path) -> None:
    raw = _raw()
    raw["tuning"]["param"] = "training.nope"
    with pytest.raises(AttributeError):
        load_config(_write(tmp_path, raw))


def test_override_config() -> None:
    cfg = load_config(CONFIGS / "tfidf_logreg_sst2.yaml")
    new = override_config(cfg, "model.logreg.C", 0.5)
    assert new.model.logreg is not None and new.model.logreg.C == 0.5
    assert cfg.model.logreg is not None and cfg.model.logreg.C != 0.5  # original untouched
    with pytest.raises(KeyError):
        override_config(cfg, "model.logreg.nope", 1)


def test_config_is_frozen() -> None:
    cfg = load_config(CONFIGS / "distilbert_sst2.yaml")
    with pytest.raises(AttributeError):
        cfg.seeds = []  # type: ignore[misc]


def test_get_device() -> None:
    assert get_device("cpu") == torch.device("cpu")
    assert get_device().type in {"cpu", "cuda", "mps"}


def test_resolve_path() -> None:
    assert resolve_path("data/raw") == REPO_ROOT / "data" / "raw"
    assert resolve_path(REPO_ROOT) == REPO_ROOT


def test_save_json_no_overwrite(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "r.json"
    save_json({"a": 1}, p)
    with pytest.raises(FileExistsError):
        save_json({"a": 2}, p)
    save_json({"a": 3}, p, overwrite=True)
    assert p.read_text(encoding="utf-8").count("3") == 1
    assert dir_size_bytes(tmp_path) == p.stat().st_size


def test_attack_config_loads_and_covers_model_recipes() -> None:
    suite = load_attack_config(CONFIGS / "attacks.yaml")
    assert suite.query_budget > 0
    for path in MODEL_CONFIGS:
        for name in load_config(path).attack.recipes:
            suite.recipe(name)  # every recipe a model config asks for is defined
    with pytest.raises(KeyError):
        suite.recipe("nope")


def test_attack_config_rejects_duplicates(tmp_path: Path) -> None:
    raw = load_raw_config(CONFIGS / "attacks.yaml")
    raw["recipes"].append(dict(raw["recipes"][0]))
    p = tmp_path / "a.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_attack_config(p)


def test_attack_config_backtranslation_section(tmp_path: Path) -> None:
    raw = load_raw_config(CONFIGS / "attacks.yaml")
    assert (
        load_attack_config(CONFIGS / "attacks.yaml").recipe("backtranslation").textattack_recipe
        is None
    )
    p = tmp_path / "a.yaml"
    no_section = {k: v for k, v in raw.items() if k != "backtranslation"}
    p.write_text(yaml.safe_dump(no_section), encoding="utf-8")
    with pytest.raises(ValueError, match="backtranslation section"):
        load_attack_config(p)
    raw["backtranslation"]["num_return_sequences"] = raw["backtranslation"]["num_beams"] + 1
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="num_return_sequences"):
        load_attack_config(p)


def test_analysis_config_loads() -> None:
    cfg = load_analysis_config(CONFIGS / "analysis.yaml")
    assert [m.experiment for m in cfg.models][0] == "tfidf_logreg_sst2"
    assert cfg.vocab_hypothesis.attacks[0] == "deepwordbug"
    assert len(cfg.report.palette) >= len(cfg.models)


@pytest.mark.parametrize(
    ("key", "value"),
    [("capacity_pairs", [["a", "a"]]), ("seeds", []), ("report.palette", ["#000000"])],
)
def test_analysis_config_rejects_bad_values(tmp_path: Path, key: str, value: object) -> None:
    raw = load_raw_config(CONFIGS / "analysis.yaml")
    *parents, leaf = key.split(".")
    node = raw
    for k in parents:
        node = node[k]
    node[leaf] = value
    path = tmp_path / "a.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_analysis_config(path)


def test_checkpoint_sha256_is_content_and_path_sensitive(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"weights")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.json").write_text("{}", encoding="utf-8")
    h = checkpoint_sha256(tmp_path)
    (tmp_path / "README.md").write_text("card", encoding="utf-8")
    assert checkpoint_sha256(tmp_path) != h
    assert checkpoint_sha256(tmp_path, exclude=("README.md",)) == h
    (tmp_path / ".cache" / "hf").mkdir(parents=True)
    (tmp_path / ".cache" / "hf" / "x.metadata").write_text("etag", encoding="utf-8")
    assert checkpoint_sha256(tmp_path, exclude=("README.md", ".cache/")) == h
    (tmp_path / "a.bin").write_bytes(b"weightz")
    assert checkpoint_sha256(tmp_path, exclude=("README.md",)) != h
