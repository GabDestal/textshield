"""Shared utilities: seeding, config loading, device selection, I/O."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

T = TypeVar("T")


# --------------------------------------------------------------------------- seeding
def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG the project touches (Python, NumPy, PyTorch CPU + CUDA).

    Args:
        seed: The seed value.
        deterministic: If True, also ask PyTorch/cuDNN for deterministic kernels. Slower,
            and some ops only warn instead of failing (``warn_only=True``).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class DataConfig:
    """Dataset and split settings.

    Attributes:
        dataset: Dataset key, one of ``src.preprocessing.DATASET_SPECS``.
        raw_dir: Directory for raw HF datasets (relative to repo root or absolute).
        processed_dir: Directory for processed splits.
        max_length: Max tokenizer length for transformer models.
        val_fraction: Fraction of the official train split held out for validation.
        split_seed: Fixed seed for the validation split and attack subset.
        attack_subset_size: Number of test examples to attack (capped at test size).
    """

    dataset: str
    raw_dir: str
    processed_dir: str
    max_length: int
    val_fraction: float
    split_seed: int
    attack_subset_size: int


@dataclass(frozen=True)
class ModelConfig:
    """Model settings.

    Attributes:
        name: HF model id or baseline name.
    """

    name: str


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters.

    Attributes:
        epochs: Number of training epochs.
        batch_size: Mini-batch size.
        learning_rate: Optimizer learning rate.
        weight_decay: AdamW weight decay.
        adversarial_training: Whether to mix adversarial examples into training.
    """

    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    adversarial_training: bool


@dataclass(frozen=True)
class AttackConfig:
    """Attack settings.

    Attributes:
        recipes: TextAttack recipe names to run.
    """

    recipes: list[str]


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment config, mirroring ``configs/*.yaml``.

    Attributes:
        experiment_name: Name used for ``results/<experiment_name>/``.
        seed: Training seed.
        data: Data settings.
        model: Model settings.
        training: Training settings.
        attack: Attack settings.
    """

    experiment_name: str
    seed: int
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    attack: AttackConfig


def _coerce(value: Any, expected: Any, where: str) -> Any:
    """Check (and minimally coerce) a YAML value against a dataclass field type.

    Args:
        value: Value parsed from YAML.
        expected: The resolved type annotation of the target field.
        where: Dotted key path, for error messages.

    Returns:
        The value, converted to a nested dataclass if ``expected`` is one.

    Raises:
        TypeError: If the value does not match the expected type.
    """
    if dataclasses.is_dataclass(expected):
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping, got {type(value).__name__}")
        return _from_dict(expected, value, where)
    origin = typing.get_origin(expected)
    if origin is list:
        if not isinstance(value, list):
            raise TypeError(f"{where}: expected a list, got {type(value).__name__}")
        (item_type,) = typing.get_args(expected)
        return [_coerce(v, item_type, f"{where}[{i}]") for i, v in enumerate(value)]
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)  # YAML `1` for a float field is fine
    if expected in (int, float) and isinstance(value, bool):
        raise TypeError(f"{where}: expected {expected.__name__}, got bool")
    if isinstance(expected, type) and not isinstance(value, expected):
        raise TypeError(f"{where}: expected {expected.__name__}, got {type(value).__name__}")
    return value


def _from_dict(cls: type[T], raw: dict[str, Any], where: str = "") -> T:
    """Recursively build a dataclass from a dict, rejecting unknown/missing keys.

    Args:
        cls: Target dataclass type.
        raw: Parsed YAML mapping.
        where: Dotted key prefix, for error messages.

    Returns:
        An instance of ``cls``.

    Raises:
        KeyError: On unknown or missing keys.
        TypeError: On type mismatches.
    """
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    prefix = f"{where}." if where else ""
    unknown = set(raw) - names
    if unknown:
        raise KeyError(f"Unknown config key(s): {sorted(prefix + k for k in unknown)}")
    missing = names - set(raw)
    if missing:
        raise KeyError(f"Missing config key(s): {sorted(prefix + k for k in missing)}")
    kwargs = {k: _coerce(raw[k], hints[k], prefix + k) for k in names}
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML experiment config into a typed, frozen dataclass.

    Args:
        path: Path to a YAML file.

    Returns:
        The parsed ``ExperimentConfig``.

    Raises:
        KeyError: If the YAML has unknown or missing keys.
        TypeError: If a value has the wrong type.
    """
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    return _from_dict(ExperimentConfig, raw)


def config_to_dict(config: Any) -> dict[str, Any]:
    """Convert a (nested) config dataclass to a plain dict, e.g. to log with results.

    Args:
        config: A dataclass instance.

    Returns:
        A JSON-serialisable dict.
    """
    return dataclasses.asdict(config)


# --------------------------------------------------------------------------- device
def get_device(prefer: str | None = None) -> torch.device:
    """Pick the compute device: CUDA, then Apple MPS, then CPU.

    Args:
        prefer: Force a device string (e.g. ``"cpu"``, ``"cuda:0"``); ``None`` = auto.

    Returns:
        The selected ``torch.device``.
    """
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- I/O
def resolve_path(path: str | Path) -> Path:
    """Resolve a config path relative to the repo root (absolute paths pass through).

    Args:
        path: Path from a config file.

    Returns:
        An absolute path.
    """
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def save_json(obj: Any, path: str | Path, overwrite: bool = False) -> Path:
    """Write ``obj`` as pretty JSON, refusing to overwrite by default.

    Args:
        obj: JSON-serialisable object.
        path: Output path; parent directories are created.
        overwrite: Allow replacing an existing file.

    Returns:
        The written path.

    Raises:
        FileExistsError: If the file exists and ``overwrite`` is False.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    return path
