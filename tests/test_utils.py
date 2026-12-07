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
    get_device,
    load_config,
    resolve_path,
    save_json,
    set_seed,
)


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


def test_load_repo_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "config.yaml")
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.data.dataset in {"sst2", "ag_news"}
    assert isinstance(cfg.training.learning_rate, float)
    assert cfg.attack.recipes


def _write(tmp_path: Path, raw: dict) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def _raw_config() -> dict:
    with open(REPO_ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_load_config_rejects_unknown_key(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["training"]["learnig_rate"] = 1e-3  # typo
    with pytest.raises(KeyError, match="training.learnig_rate"):
        load_config(_write(tmp_path, raw))


def test_load_config_rejects_missing_key(tmp_path: Path) -> None:
    raw = _raw_config()
    del raw["data"]["split_seed"]
    with pytest.raises(KeyError, match="data.split_seed"):
        load_config(_write(tmp_path, raw))


def test_load_config_type_checks(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["training"]["epochs"] = "three"
    with pytest.raises(TypeError, match="training.epochs"):
        load_config(_write(tmp_path, raw))


def test_load_config_int_for_float_ok(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["training"]["weight_decay"] = 0
    cfg = load_config(_write(tmp_path, raw))
    assert cfg.training.weight_decay == 0.0
    assert isinstance(cfg.training.weight_decay, float)


def test_config_is_frozen() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "config.yaml")
    with pytest.raises(AttributeError):
        cfg.seed = 0  # type: ignore[misc]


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
