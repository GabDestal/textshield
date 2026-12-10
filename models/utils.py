"""Shared utilities: seeding, config loading, device selection, I/O."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

T = TypeVar("T")

MODEL_TYPES: tuple[str, ...] = ("tfidf_logreg", "bilstm", "hf")
SELECTION_METRICS: tuple[str, ...] = ("accuracy", "macro_f1")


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


# --------------------------------------------------------------------------- config schema
@dataclass(frozen=True)
class DataConfig:
    """Dataset and split settings.

    Attributes:
        dataset: Dataset key, one of ``src.preprocessing.DATASET_SPECS``.
        raw_dir: Directory for raw HF datasets (relative to repo root or absolute).
        processed_dir: Directory for processed splits.
        max_length: Max sequence length in tokens (subwords for HF, words for BiLSTM).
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
class TfidfConfig:
    """TF-IDF vectorizer settings.

    Attributes:
        max_features: Vocabulary cap (most frequent n-grams).
        ngram_min: Smallest n-gram order.
        ngram_max: Largest n-gram order.
        min_df: Minimum document frequency for an n-gram.
        sublinear_tf: Use ``1 + log(tf)``.
        lowercase: Lowercase before tokenizing.
    """

    max_features: int
    ngram_min: int
    ngram_max: int
    min_df: int
    sublinear_tf: bool
    lowercase: bool


@dataclass(frozen=True)
class LogRegConfig:
    """Logistic regression settings.

    Attributes:
        C: Inverse L2 regularisation strength.
        max_iter: Solver iteration cap.
    """

    C: float
    max_iter: int


@dataclass(frozen=True)
class BiLSTMConfig:
    """BiLSTM architecture and vocabulary settings.

    Attributes:
        embedding_dim: Word embedding size (trained from scratch).
        hidden_dim: LSTM hidden size per direction.
        num_layers: Stacked LSTM layers.
        dropout: Dropout on embeddings and on the pooled representation.
        min_freq: Minimum train-set frequency for a word to enter the vocabulary.
        max_vocab_size: Vocabulary cap (including special tokens).
        lowercase: Lowercase before tokenizing.
    """

    embedding_dim: int
    hidden_dim: int
    num_layers: int
    dropout: float
    min_freq: int
    max_vocab_size: int
    lowercase: bool


@dataclass(frozen=True)
class ModelConfig:
    """Model settings. Exactly the sections needed by ``type`` must be present.

    Attributes:
        type: One of ``MODEL_TYPES``.
        name: HF model id (for ``hf``) or a descriptive name.
        tfidf: Required for ``tfidf_logreg``.
        logreg: Required for ``tfidf_logreg``.
        bilstm: Required for ``bilstm``.
    """

    type: str
    name: str
    tfidf: TfidfConfig | None = None
    logreg: LogRegConfig | None = None
    bilstm: BiLSTMConfig | None = None


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters for neural models (BiLSTM, transformers).

    Attributes:
        epochs: Maximum number of epochs.
        batch_size: Training mini-batch size.
        eval_batch_size: Batch size for validation/test inference.
        learning_rate: Peak AdamW learning rate.
        weight_decay: AdamW weight decay.
        warmup_ratio: Fraction of total steps with linear LR warmup.
        max_grad_norm: Gradient clipping norm.
        evals_per_epoch: Validation evaluations per epoch (early-stopping granularity).
        early_stopping_patience: Stop after this many evaluations without improvement.
        selection_metric: Validation metric used for checkpoint selection.
        bucket_size_multiplier: Length bucketing: sort chunks of ``batch_size * k`` shuffled
            examples by length before batching (less padding). ``1`` disables.
        fp16: Mixed precision (only applied on CUDA).
        adversarial_training: Unused and must be false: Phase 4 defenses are a ``defense:``
            section. Kept so the stored configs of finished runs still match.
    """

    epochs: int
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    max_grad_norm: float
    evals_per_epoch: int
    early_stopping_patience: int
    selection_metric: str
    bucket_size_multiplier: int
    fp16: bool
    adversarial_training: bool


@dataclass(frozen=True)
class TuningConfig:
    """One-dimensional hyperparameter grid, evaluated on validation only.

    Attributes:
        param: Dotted config path, e.g. ``training.learning_rate`` or ``model.logreg.C``.
        values: Values to try.
    """

    param: str
    values: list[float]


@dataclass(frozen=True)
class AttackConfig:
    """Attack settings.

    Attributes:
        recipes: TextAttack recipe names to run.
    """

    recipes: list[str]


@dataclass(frozen=True)
class DefenseConfig:
    """Training-set defense of a defended experiment (Phase 4, ``docs/phase4_defenses.md``).

    Attributes:
        type: One of ``DEFENSE_TYPES``: ``adversarial`` (adversarial training), ``eda`` or
            ``backtranslation`` (data augmentation).
        ratio: Added examples as a fraction of the clean training set.
        base_experiment: The clean experiment this one is compared to (same model and
            hyperparameters). Its same-seed checkpoint generates the adversarial examples, and
            the originals of those examples are the phrases EDA / back-translation augment.
    """

    type: str
    ratio: float
    base_experiment: str


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment config, mirroring ``configs/*.yaml``.

    Attributes:
        experiment_name: Name used for ``results/<experiment_name>/``.
        seeds: Training seeds (one run each); ``--seed`` picks one.
        data: Data settings.
        model: Model settings.
        attack: Attack settings.
        training: Neural training settings (required for ``bilstm`` and ``hf``).
        tuning: Optional validation grid.
        defense: Optional training-set defense (Phase 4); absent for clean models.
    """

    experiment_name: str
    seeds: list[int]
    data: DataConfig
    model: ModelConfig
    attack: AttackConfig
    training: TrainingConfig | None = None
    tuning: TuningConfig | None = None
    defense: DefenseConfig | None = None


@dataclass(frozen=True)
class RecipeConfig:
    """One TextAttack recipe.

    Attributes:
        name: Short name used in result paths (``results/attacks/<model>/<name>/<seed>``).
        textattack_recipe: Class name in ``textattack.attack_recipes``; ``None`` for our own
            back-translation attack (settings in :class:`BacktranslationConfig`).
    """

    name: str
    textattack_recipe: str | None = None


@dataclass(frozen=True)
class SimilarityConfig:
    """Sentence-embedding similarity between original and adversarial text.

    Attributes:
        model_name: sentence-transformers model.
        batch_size: Encoding batch size.
    """

    model_name: str
    batch_size: int


@dataclass(frozen=True)
class BacktranslationConfig:
    """Sentence-level back-translation attack (``docs/backtranslation_attack.md``).

    Attributes:
        pivots: Pivot languages (en -> pivot -> en).
        forward_model: MarianMT name template for en -> pivot (``{pivot}`` is substituted).
        backward_model: MarianMT name template for pivot -> en.
        num_beams: Beam size of each translation hop.
        num_return_sequences: Hypotheses kept per hop (candidates per pivot = its square).
        max_new_tokens: Generation length cap per hop.
        batch_size: Sentences per translation call.
        tau: Similarity threshold: only candidates at least this similar may be used.
        tau_grid: Thresholds of the reported ASR-vs-tau curve.
        calibration_bins: Similarity bin edges for the manual tau calibration (last bin closed).
        calibration_per_bin: Candidates labelled per bin.
        min_label_preservation: Pre-registered bar of the tau rule (see ``select_tau``).
    """

    pivots: list[str]
    forward_model: str
    backward_model: str
    num_beams: int
    num_return_sequences: int
    max_new_tokens: int
    batch_size: int
    tau: float
    tau_grid: list[float]
    calibration_bins: list[float]
    calibration_per_bin: int
    min_label_preservation: float


@dataclass(frozen=True)
class LabellingConfig:
    """Manual-labelling sheet (tau calibration + error analysis of successful attacks).

    Attributes:
        seed: Sampling seed, and the only training seed whose attacks are sampled.
        models: Model experiments whose successful attacks are sampled.
        attacks: TextAttack recipes whose successful attacks are sampled.
        n_attacks: Successful attacks in the sheet, stratified by model x attack.
    """

    seed: int
    models: list[str]
    attacks: list[str]
    n_attacks: int


@dataclass(frozen=True)
class AttackSuiteConfig:
    """Attack settings shared by every model (``configs/attacks.yaml``).

    Attributes:
        query_budget: Max model queries per attacked example.
        model_batch_size: Texts per model call inside TextAttack.
        time_limit_s: Wall-clock cap per run invocation (the run resumes on re-run).
        tie_tolerance: Top-2 probability margin below which a clean prediction may differ
            between our classifier and TextAttack's wrapper (numerical near-tie).
        recipes: Available recipes.
        similarity: Similarity metric settings.
        backtranslation: Settings of the back-translation attack (if a recipe uses it).
        labelling: Manual-labelling sheet settings.
    """

    query_budget: int
    model_batch_size: int
    time_limit_s: float
    tie_tolerance: float
    recipes: list[RecipeConfig]
    similarity: SimilarityConfig
    backtranslation: BacktranslationConfig | None = None
    labelling: LabellingConfig | None = None

    def recipe(self, name: str) -> RecipeConfig:
        """Look a recipe up by name.

        Args:
            name: Recipe short name.

        Returns:
            The recipe entry.

        Raises:
            KeyError: If no recipe has this name.
        """
        for r in self.recipes:
            if r.name == name:
                return r
        raise KeyError(f"Unknown attack {name!r}; known: {[r.name for r in self.recipes]}")


@dataclass(frozen=True)
class SourcePoolConfig:
    """Train phrases every defense draws from (one pool for every model and defense).

    Attributes:
        min_words: Minimum words of an eligible train phrase.
        seed: Seed of the one shuffle of the eligible phrases.
        size: Prefix of the shuffled phrases used: attacked for adversarial training, and
            back-translated once for augmentation.
    """

    min_words: int
    seed: int
    size: int


@dataclass(frozen=True)
class AdversarialGenConfig:
    """Generation of adversarial training examples against the clean model.

    Attributes:
        recipes: Attack recipes (``configs/attacks.yaml`` names), equal shares; each attacks
            its own interleaved stream of the source pool.
        time_limit_s: Wall-clock cap per (seed, recipe) invocation; generation resumes.
    """

    recipes: list[str]
    time_limit_s: float


@dataclass(frozen=True)
class EdaConfig:
    """EDA augmentation (``textattack.augmentation.EasyDataAugmenter``).

    Attributes:
        pct_words_to_swap: Fraction of words each EDA operation changes.
        transformations_per_example: Augmented copies per phrase (the first is kept).
    """

    pct_words_to_swap: float
    transformations_per_example: int


@dataclass(frozen=True)
class BtAugmentConfig:
    """Back-translation augmentation (models from ``configs/attacks.yaml``).

    Attributes:
        pivots: Pivot languages; one is drawn per phrase.
        num_beams: Beam size per hop (top-1 hypothesis kept).
        batch_size: Sentences per translation call.
    """

    pivots: list[str]
    num_beams: int
    batch_size: int


@dataclass(frozen=True)
class StatisticsConfig:
    """Significance testing of defended vs clean models.

    Attributes:
        n_bootstrap: Paired bootstrap resamples (primary test).
        ci_level: Confidence level of the intervals.
        alpha: Family-wise error rate (Holm over every comparison of the report).
        seed: Bootstrap RNG seed.
        mcnemar_exact_below: Exact binomial McNemar below this many discordant pairs.
        attacks: Attacks whose under-attack accuracy is compared.
    """

    n_bootstrap: int
    ci_level: float
    alpha: float
    seed: int
    mcnemar_exact_below: int
    attacks: list[str]


@dataclass(frozen=True)
class DefenseSuiteConfig:
    """Settings shared by every defense (``configs/defenses.yaml``).

    Attributes:
        source: Source phrase pool.
        pool_ratio: Largest added-examples ratio; generated once, smaller ratios are nested
            subsets of it.
        subset_seed: Seed of the nested subsets.
        adversarial: Adversarial example generation.
        eda: EDA settings.
        backtranslation: Back-translation augmentation settings.
        statistics: Significance testing.
    """

    source: SourcePoolConfig
    pool_ratio: float
    subset_seed: int
    adversarial: AdversarialGenConfig
    eda: EdaConfig
    backtranslation: BtAugmentConfig
    statistics: StatisticsConfig


DEFENSE_TYPES: tuple[str, ...] = ("adversarial", "eda", "backtranslation")


@dataclass(frozen=True)
class NamedModel:
    """A clean experiment and its display name.

    Attributes:
        experiment: Experiment name (``results/<experiment>/``).
        name: Display name in tables and figures.
    """

    experiment: str
    name: str


@dataclass(frozen=True)
class NamedAttack:
    """An attack and its display name.

    Attributes:
        key: Attack name (``results/attacks/<model>/<key>/``).
        name: Display name.
    """

    key: str
    name: str


@dataclass(frozen=True)
class VocabHypothesisConfig:
    """BiLSTM hypothesis 1: attack edits become ``<unk>`` for a word vocabulary.

    Attributes:
        attacks: Attacks whose perturbed words are examined (character level first).
        seed: Seed of the runs examined.
        bilstm: Word-vocabulary experiments (their ``vocab.json`` is read).
        transformer: Subword experiments (their tokenizer is read).
    """

    attacks: list[str]
    seed: int
    bilstm: list[str]
    transformer: list[str]


@dataclass(frozen=True)
class TransferConfig:
    """Clean-model adversarial examples replayed on defended models.

    Attributes:
        attacks: Attacks whose successful examples are replayed.
        device: Inference device.
        batch_size: Inference batch size.
    """

    attacks: list[str]
    device: str
    batch_size: int


@dataclass(frozen=True)
class ReportStyleConfig:
    """Report outputs and figure style.

    Attributes:
        figures_dir: Figure output folder.
        numbers_path: ``numbers.md`` output path.
        dpi: PNG resolution.
        font_size: Base font size (pt).
        palette: Categorical colors, fixed slot order (one per clean model first).
        sequential: Light-to-dark single-hue ramp (heatmaps).
        ink: Primary text color.
        ink_secondary: Axis/legend text color.
        grid: Grid line color.
        neutral: Neutral mark color (non-significant, reference lines).
    """

    figures_dir: str
    numbers_path: str
    dpi: int
    font_size: float
    palette: list[str]
    sequential: list[str]
    ink: str
    ink_secondary: str
    grid: str
    neutral: str


@dataclass(frozen=True)
class AnalysisConfig:
    """Phase 5/7 analysis and report settings (``configs/analysis.yaml``).

    Attributes:
        dataset: Dataset name.
        out_dir: Derived analysis outputs.
        seeds: Training seeds.
        models: Clean models in capacity order.
        attacks: Attacks in display order.
        capacity_pairs: ``[larger, smaller]`` experiment pairs for the capacity ablation.
        vocab_hypothesis: BiLSTM hypothesis 1 settings.
        transfer: Transfer check settings.
        report: Figures and numbers settings.
    """

    dataset: str
    out_dir: str
    seeds: list[int]
    models: list[NamedModel]
    attacks: list[NamedAttack]
    capacity_pairs: list[list[str]]
    vocab_hypothesis: VocabHypothesisConfig
    transfer: TransferConfig
    report: ReportStyleConfig


@dataclass(frozen=True)
class HubModelConfig:
    """One checkpoint to publish.

    Attributes:
        experiment: Experiment name.
        seed: Training seed.
        repo_name: Hub repository name (under the logged-in account).
    """

    experiment: str
    seed: int
    repo_name: str


@dataclass(frozen=True)
class HubConfig:
    """Hugging Face Hub publishing settings (``configs/hub.yaml``).

    Attributes:
        github_url: Code repository, linked from the model cards.
        license: License of the published weights.
        base_model: Pretrained model the checkpoints were fine-tuned from.
        private: Create the Hub repositories as private.
        models: Checkpoints to publish.
    """

    github_url: str
    license: str
    base_model: str
    private: bool
    models: list[HubModelConfig]


@dataclass(frozen=True)
class HubCheckpoint:
    """A checkpoint published on the Hugging Face Hub, pinned and checksummed.

    Attributes:
        repo_id: Model repository, ``<user>/<name>``.
        revision: Full commit hash (a branch name could move under the results).
        sha256: Expected :func:`checkpoint_sha256` of the downloaded files; the value the
            attack runs recorded (``results/attacks/<experiment>/*/<seed>/run.json``).
    """

    repo_id: str
    revision: str
    sha256: str


@dataclass(frozen=True)
class DemoModelConfig:
    """One model shown in the demo.

    Attributes:
        name: Display name.
        experiment: Experiment name (checkpoint folder under the checkpoint root).
        seed: Training seed (checkpoint subfolder).
        hub: Where to download the checkpoint when it is not under the checkpoint root.
    """

    name: str
    experiment: str
    seed: int
    hub: HubCheckpoint | None = None


@dataclass(frozen=True)
class DemoConfig:
    """Streamlit demo settings (``configs/demo.yaml``).

    Attributes:
        checkpoint_root: Folder holding ``<experiment>/<seed>/`` checkpoints.
        device: Inference device (``cpu`` keeps latencies comparable across machines).
        seed: Seed set before every live attack (DeepWordBug's edits are random).
        max_words: Longest accepted input, in whitespace words.
        max_chars: Longest accepted raw input, in characters (checked before cleaning).
        attacks: Live attacks offered (``configs/attacks.yaml`` TextAttack recipe names).
        clean: The undefended model.
        defended: The defended model.
        examples: Example inputs.
    """

    checkpoint_root: str
    device: str
    seed: int
    max_words: int
    max_chars: int
    attacks: list[str]
    clean: DemoModelConfig
    defended: DemoModelConfig
    examples: list[str]


# --------------------------------------------------------------------------- config loading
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
    origin = typing.get_origin(expected)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(expected)
        if value is None:
            if type(None) in args:
                return None
            raise TypeError(f"{where}: may not be null")
        (inner,) = [a for a in args if a is not type(None)]
        return _coerce(value, inner, where)
    if dataclasses.is_dataclass(expected):
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping, got {type(value).__name__}")
        return _from_dict(expected, value, where)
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

    Fields with a default (only the optional ``X | None`` sections) may be omitted.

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
    fields = dataclasses.fields(cls)  # type: ignore[arg-type]
    names = {f.name for f in fields}
    required = {f.name for f in fields if f.default is dataclasses.MISSING}
    prefix = f"{where}." if where else ""
    unknown = set(raw) - names
    if unknown:
        raise KeyError(f"Unknown config key(s): {sorted(prefix + k for k in unknown)}")
    missing = required - set(raw)
    if missing:
        raise KeyError(f"Missing config key(s): {sorted(prefix + k for k in missing)}")
    kwargs = {k: _coerce(v, hints[k], prefix + k) for k, v in raw.items()}
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins).

    Args:
        base: Parent mapping.
        override: Child mapping.

    Returns:
        The merged mapping.
    """
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_raw_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config, resolving ``inherit: <relative path>`` chains.

    Args:
        path: Path to a YAML file.

    Returns:
        The merged raw mapping (without the ``inherit`` key).

    Raises:
        TypeError: If the top level is not a mapping.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    parent = raw.pop("inherit", None)
    if parent is not None:
        raw = _deep_merge(load_raw_config(path.parent / parent), raw)
    return raw


def validate_config(cfg: ExperimentConfig) -> ExperimentConfig:
    """Check cross-field constraints that the type schema cannot express.

    Args:
        cfg: Parsed config.

    Returns:
        The same config.

    Raises:
        ValueError: If a constraint is violated.
    """
    m = cfg.model
    if m.type not in MODEL_TYPES:
        raise ValueError(f"model.type must be one of {MODEL_TYPES}, got {m.type!r}")
    needs = {
        "tfidf_logreg": ("model.tfidf", "model.logreg"),
        "bilstm": ("model.bilstm", "training"),
        "hf": ("training",),
    }[m.type]
    for dotted in needs:
        if _get_dotted(cfg, dotted) is None:
            raise ValueError(f"model.type={m.type!r} requires `{dotted}`")
    if cfg.training is not None and cfg.training.selection_metric not in SELECTION_METRICS:
        raise ValueError(f"training.selection_metric must be one of {SELECTION_METRICS}")
    if not cfg.seeds:
        raise ValueError("seeds must not be empty")
    if cfg.tuning is not None:
        _get_dotted(cfg, cfg.tuning.param)  # raises if the path does not exist
    d = cfg.defense
    if d is not None:
        if d.type not in DEFENSE_TYPES:
            raise ValueError(f"defense.type must be one of {DEFENSE_TYPES}, got {d.type!r}")
        if not 0 < d.ratio <= 1:
            raise ValueError("defense.ratio must be in (0, 1]")
        if d.base_experiment == cfg.experiment_name:
            raise ValueError("defense.base_experiment must name the clean experiment")
    if cfg.training is not None and cfg.training.adversarial_training:
        raise ValueError("training.adversarial_training is unused: set a `defense:` section")
    return cfg


def _get_dotted(obj: Any, dotted: str) -> Any:
    """Read a nested attribute by dotted path.

    Args:
        obj: Root object.
        dotted: Path like ``training.learning_rate``.

    Returns:
        The attribute value.

    Raises:
        AttributeError: If a path component does not exist.
    """
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML experiment config into a typed, frozen, validated dataclass.

    Args:
        path: Path to a YAML file (may use ``inherit:``).

    Returns:
        The parsed ``ExperimentConfig``.

    Raises:
        KeyError: If the YAML has unknown or missing keys.
        TypeError: If a value has the wrong type.
        ValueError: If cross-field constraints fail.
    """
    return validate_config(_from_dict(ExperimentConfig, load_raw_config(path)))


def load_attack_config(path: str | Path) -> AttackSuiteConfig:
    """Load and validate ``configs/attacks.yaml``.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed config.

    Raises:
        ValueError: On a non-positive budget/time limit or duplicate recipe names.
    """
    cfg = _from_dict(AttackSuiteConfig, load_raw_config(path))
    if cfg.query_budget <= 0 or cfg.time_limit_s <= 0 or cfg.model_batch_size <= 0:
        raise ValueError("query_budget, time_limit_s and model_batch_size must be positive")
    names = [r.name for r in cfg.recipes]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate recipe names: {names}")
    if any(r.textattack_recipe is None for r in cfg.recipes) and cfg.backtranslation is None:
        raise ValueError("A recipe without textattack_recipe needs the backtranslation section")
    bt = cfg.backtranslation
    if bt is not None:
        if not bt.pivots or min(bt.num_beams, bt.max_new_tokens, bt.batch_size) <= 0:
            raise ValueError("backtranslation: pivots, num_beams, max_new_tokens, batch_size")
        if not 0 < bt.num_return_sequences <= bt.num_beams:
            raise ValueError("backtranslation.num_return_sequences must be in 1..num_beams")
        if not all(-1.0 <= t <= 1.0 for t in [bt.tau, *bt.tau_grid, *bt.calibration_bins]):
            raise ValueError("backtranslation tau values are cosines, in [-1, 1]")
        if sorted(bt.calibration_bins) != bt.calibration_bins or len(bt.calibration_bins) < 2:
            raise ValueError("backtranslation.calibration_bins must be >= 2 increasing edges")
        if not 0 < bt.min_label_preservation <= 1 or bt.calibration_per_bin <= 0:
            raise ValueError("min_label_preservation in (0, 1], calibration_per_bin > 0")
    return cfg


def load_defense_config(path: str | Path) -> DefenseSuiteConfig:
    """Load and validate ``configs/defenses.yaml``.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed config.

    Raises:
        ValueError: On out-of-range values.
    """
    cfg = _from_dict(DefenseSuiteConfig, load_raw_config(path))
    s, st = cfg.source, cfg.statistics
    if s.min_words < 1 or s.size < 1:
        raise ValueError("source.min_words and source.size must be positive")
    if not 0 < cfg.pool_ratio <= 1:
        raise ValueError("pool_ratio must be in (0, 1]")
    if not cfg.adversarial.recipes or cfg.adversarial.time_limit_s <= 0:
        raise ValueError("adversarial: recipes must be non-empty, time_limit_s positive")
    if not 0 < cfg.eda.pct_words_to_swap <= 1 or cfg.eda.transformations_per_example < 1:
        raise ValueError("eda: pct_words_to_swap in (0, 1], transformations_per_example >= 1")
    bt = cfg.backtranslation
    if not bt.pivots or bt.num_beams < 1 or bt.batch_size < 1:
        raise ValueError("backtranslation: pivots, num_beams >= 1, batch_size >= 1")
    if st.n_bootstrap < 1 or not 0 < st.ci_level < 1 or not 0 < st.alpha < 1:
        raise ValueError("statistics: n_bootstrap >= 1, ci_level and alpha in (0, 1)")
    if not st.attacks:
        raise ValueError("statistics.attacks must be non-empty")
    return cfg


def load_analysis_config(path: str | Path) -> AnalysisConfig:
    """Load and validate ``configs/analysis.yaml``.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed config.

    Raises:
        ValueError: On empty lists, malformed pairs, or fewer colors than models.
    """
    cfg = _from_dict(AnalysisConfig, load_raw_config(path))
    if not cfg.seeds or not cfg.models or not cfg.attacks:
        raise ValueError("seeds, models and attacks must be non-empty")
    if any(len(p) != 2 or p[0] == p[1] for p in cfg.capacity_pairs):
        raise ValueError("capacity_pairs: each entry is [larger, smaller], two different models")
    if len(cfg.report.palette) < len(cfg.models) or len(cfg.report.sequential) < 2:
        raise ValueError("report: one palette color per model, >= 2 sequential steps")
    if cfg.transfer.batch_size < 1 or cfg.report.dpi < 1:
        raise ValueError("transfer.batch_size and report.dpi must be positive")
    return cfg


def load_hub_config(path: str | Path) -> HubConfig:
    """Load and validate ``configs/hub.yaml``.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed config.

    Raises:
        ValueError: On no models or duplicate repository names.
    """
    cfg = _from_dict(HubConfig, load_raw_config(path))
    names = [m.repo_name for m in cfg.models]
    if not names or len(set(names)) != len(names):
        raise ValueError("models must be non-empty with distinct repo_name")
    return cfg


def load_demo_config(path: str | Path) -> DemoConfig:
    """Load and validate ``configs/demo.yaml``.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed config.

    Raises:
        ValueError: On out-of-range values or an example longer than the input limits.
    """
    cfg = _from_dict(DemoConfig, load_raw_config(path))
    if cfg.max_words < 1 or cfg.max_chars < 1:
        raise ValueError("max_words and max_chars must be positive")
    if not cfg.attacks:
        raise ValueError("attacks must be non-empty")
    for ex in cfg.examples:
        if len(ex) > cfg.max_chars or len(ex.split()) > cfg.max_words:
            raise ValueError(f"example exceeds the input limits: {ex[:40]!r}")
    for model in (cfg.clean, cfg.defended):
        hub = model.hub
        if hub is None:
            continue
        if not re.fullmatch(r"[0-9a-f]{40}", hub.revision):
            raise ValueError(f"{model.experiment}: hub.revision must be a full commit hash")
        if not re.fullmatch(r"[0-9a-f]{64}", hub.sha256):
            raise ValueError(f"{model.experiment}: hub.sha256 must be a sha256 hex digest")
        if hub.repo_id.count("/") != 1:
            raise ValueError(f"{model.experiment}: hub.repo_id must be <user>/<name>")
    return cfg


def override_config(cfg: ExperimentConfig, dotted: str, value: Any) -> ExperimentConfig:
    """Return a copy of ``cfg`` with one nested value replaced (re-validated).

    Args:
        cfg: Base config.
        dotted: Path like ``training.learning_rate``.
        value: New value.

    Returns:
        The new config.

    Raises:
        KeyError: If the path does not exist.
    """
    raw = config_to_dict(cfg)
    node = raw
    *parents, leaf = dotted.split(".")
    for part in parents:
        node = node[part]
    if leaf not in node:
        raise KeyError(f"Unknown config path: {dotted}")
    node[leaf] = value
    return validate_config(_from_dict(ExperimentConfig, raw))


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


def _cpu_name() -> str:
    """Human-readable CPU model name (best effort, cross-platform).

    Returns:
        e.g. ``"Intel(R) Core(TM) Ultra 7 155H"``; falls back to ``platform.processor()``.
    """
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            )
            return out.stdout.strip()
    except (OSError, IndexError):
        pass
    return platform.processor() or "unknown"


def hardware_info(device: torch.device | None = None) -> dict[str, Any]:
    """Describe the machine a run used, for every results JSON.

    Args:
        device: The device the run used (adds the GPU name when it is CUDA).

    Returns:
        ``{"device", "cpu", "gpu", "cpu_threads", "ram_gb", "platform"}``.
    """
    gpu = None
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        gpu = torch.cuda.get_device_name(device if device is not None else 0)
    ram_gb = None
    try:
        ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (AttributeError, ValueError, OSError):  # Windows has no sysconf
        if platform.system() == "Windows":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [  # noqa: RUF012 - ctypes layout
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(stat.ullTotalPhys / 1024**3, 1)
    return {
        "device": str(device) if device is not None else None,
        "cpu": _cpu_name(),
        "gpu": gpu,
        "cpu_threads": torch.get_num_threads(),
        "ram_gb": ram_gb,
        "platform": platform.platform(),
    }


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


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters.

    Args:
        model: A PyTorch module.

    Returns:
        Number of parameters with ``requires_grad``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def checkpoint_sha256(directory: str | Path, exclude: tuple[str, ...] = ()) -> str:
    """Hash every file of a checkpoint, to tie results to the exact model.

    Used by the attack runs (``run.json``) and to verify checkpoints downloaded for the demo.

    Args:
        directory: Checkpoint directory.
        exclude: Relative paths to leave out (e.g. a Hub repo's model card); an entry ending
            in ``/`` leaves out a whole directory.

    Returns:
        Hex digest over sorted relative paths and file bytes.
    """
    directory = Path(directory)
    dirs = tuple(e for e in exclude if e.endswith("/"))

    def kept(p: Path) -> bool:
        rel = p.relative_to(directory).as_posix()
        return rel not in exclude and not rel.startswith(dirs)

    h = hashlib.sha256()
    for f in sorted(p for p in directory.rglob("*") if p.is_file() and kept(p)):
        h.update(f.relative_to(directory).as_posix().encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def dir_size_bytes(path: str | Path) -> int:
    """Total size of all files under a directory (checkpoint size for the report/demo).

    Args:
        path: Directory.

    Returns:
        Size in bytes.
    """
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
