"""Logic behind the Streamlit demo (``app.py``), kept out of the UI so it can be unit-tested.

Design:

* Input goes through :func:`src.preprocessing.clean_text`, the cleaning used for training, so the
  demo model sees the same surface form it was trained and evaluated on.
* Too-long input is rejected, not truncated: the models cut at 128 tokens, and a silently cut
  review would be classified on text the user cannot see.
* A live attack uses the model's own prediction as the label to attack. The demo has no gold
  label, so "success" means the attack flipped the model's decision. That is also the batch
  runs' definition once their (correctly classified) examples are restricted to successes.
* The attack objects are the ones the batch runs use (:func:`src.attacks.build_attack`, same
  query budget from ``configs/attacks.yaml``), seeded before every attack, so a demo result
  matches what the robustness tables measure. For DeepWordBug it can still differ from the
  batch run on the same sentence: the batch seeds each example with its subset index.
* Changed words are found with a word-level diff (``difflib``) of the two texts rather than
  TextAttack's position-wise diff, so the same code would highlight a paraphrase.
"""

from __future__ import annotations

import difflib
import html
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from models.utils import (
    AttackSuiteConfig,
    DemoConfig,
    DemoModelConfig,
    HubCheckpoint,
    checkpoint_sha256,
    count_parameters,
    dir_size_bytes,
    resolve_path,
    set_seed,
)
from src.inference import TextClassifier
from src.preprocessing import clean_text

CHECKPOINT_ROOT_ENV = "TEXTSHIELD_CHECKPOINT_ROOT"
# Files of a Hub model repo that are not part of the checkpoint (the model card).
HUB_NON_CHECKPOINT_FILES = ("README.md", ".gitattributes")
# Written by snapshot_download(local_dir=...) next to the files; not part of the checkpoint.
DOWNLOAD_METADATA_DIR = ".cache/"
BYTES_PER_MB = 1024**2


class InputError(ValueError):
    """User input the demo refuses, with a message meant for the user."""


def prepare_text(text: str, max_words: int, max_chars: int) -> str:
    """Validate and clean one user input.

    Args:
        text: Raw text from the text box.
        max_words: Longest accepted input, in whitespace words (after cleaning).
        max_chars: Longest accepted raw input, in characters.

    Returns:
        The cleaned text.

    Raises:
        InputError: If the input is empty (after cleaning) or too long.
    """
    if len(text) > max_chars:
        raise InputError(f"Input is {len(text)} characters; the limit is {max_chars}.")
    cleaned = clean_text(text)
    if not cleaned:
        raise InputError("Enter some text to classify.")
    n_words = len(cleaned.split())
    if n_words > max_words:
        raise InputError(
            f"Input is {n_words} words; the limit is {max_words} (the models truncate long "
            "inputs, so they would classify text you cannot see)."
        )
    return cleaned


def checkpoint_dir(cfg: DemoConfig, model: DemoModelConfig) -> Path:
    """Checkpoint folder of a demo model.

    Args:
        cfg: Demo settings.
        model: Which model.

    Returns:
        ``<root>/<experiment>/<seed>``; the root is ``$TEXTSHIELD_CHECKPOINT_ROOT`` if set,
        else ``cfg.checkpoint_root``.
    """
    root = os.environ.get(CHECKPOINT_ROOT_ENV) or cfg.checkpoint_root
    return resolve_path(root) / model.experiment / str(model.seed)


class ChecksumError(RuntimeError):
    """A downloaded checkpoint is not the one the results were computed with."""


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """Where a demo model's checkpoint comes from.

    Attributes:
        directory: Folder to load (local checkpoint or Hub snapshot).
        source: ``local``, ``hub`` or ``missing``.
        verified: Whether the files hash to ``hub.sha256`` (None: no hub entry to compare).
    """

    directory: Path
    source: str
    verified: bool | None


def hub_download_dir(hub: HubCheckpoint, cache_root: Path | None = None) -> Path:
    """Folder a pinned Hub checkpoint is downloaded to.

    A plain folder (``snapshot_download(local_dir=...)`` copies files) rather than the HF
    cache's snapshot layout, which uses symlinks that Windows refuses without Developer Mode.

    Args:
        hub: The pinned checkpoint.
        cache_root: Defaults to ``$HF_HOME`` (``~/.cache/huggingface``).

    Returns:
        ``<cache_root>/textshield/<user>--<repo>/<revision>``.
    """
    if cache_root is None:
        from huggingface_hub import constants

        cache_root = Path(constants.HF_HOME)
    return cache_root / "textshield" / hub.repo_id.replace("/", "--") / hub.revision


def resolve_checkpoint(
    cfg: DemoConfig,
    model: DemoModelConfig,
    download: Callable[..., str] | None = None,
    cache_root: Path | None = None,
) -> ResolvedCheckpoint:
    """Find a demo model's checkpoint: local folder first, else the pinned Hub revision.

    A local checkpoint is used as is (it may be a re-trained model) and only reported as
    verified or not. A Hub download is refused unless it hashes to the value the attack runs
    recorded, so the demo always shows the models the report's numbers come from.

    Args:
        cfg: Demo settings.
        model: Which model.
        download: ``huggingface_hub.snapshot_download`` (injectable for tests).
        cache_root: Where downloads go (:func:`hub_download_dir`); not ``checkpoints/``.

    Returns:
        The resolved checkpoint.

    Raises:
        ChecksumError: If the downloaded files do not match ``model.hub.sha256``.
    """
    local = checkpoint_dir(cfg, model)
    hub = model.hub
    if (local / "meta.json").exists():
        verified = None if hub is None else checkpoint_sha256(local) == hub.sha256
        return ResolvedCheckpoint(local, "local", verified)
    if hub is None:
        return ResolvedCheckpoint(local, "missing", None)
    target = hub_download_dir(hub, cache_root)
    exclude = (*HUB_NON_CHECKPOINT_FILES, DOWNLOAD_METADATA_DIR)
    if (target / "meta.json").exists() and checkpoint_sha256(target, exclude) == hub.sha256:
        return ResolvedCheckpoint(target, "hub", True)  # verified copy: no network needed
    if download is None:
        from huggingface_hub import snapshot_download as download
    download(
        repo_id=hub.repo_id,
        revision=hub.revision,
        local_dir=str(target),
        ignore_patterns=list(HUB_NON_CHECKPOINT_FILES),
    )
    got = checkpoint_sha256(target, exclude)
    if got != hub.sha256:
        raise ChecksumError(
            f"{hub.repo_id}@{hub.revision[:7]}: sha256 {got[:12]}… != expected "
            f"{hub.sha256[:12]}… (configs/demo.yaml); refusing to load it. Delete {target} "
            "to download it again."
        )
    return ResolvedCheckpoint(target, "hub", True)


@dataclass(frozen=True)
class Prediction:
    """One timed prediction.

    Attributes:
        label: Predicted class name.
        label_id: Predicted class id.
        confidence: Probability of the predicted class.
        probs: Probability per class name.
        latency_ms: Wall-clock time of the model call, in milliseconds.
    """

    label: str
    label_id: int
    confidence: float
    probs: dict[str, float]
    latency_ms: float


def predict_timed(classifier: TextClassifier, text: str) -> Prediction:
    """Classify one text and time the model call.

    Args:
        classifier: Loaded classifier.
        text: Cleaned input.

    Returns:
        The prediction with its latency.
    """
    start = time.perf_counter()
    probs = classifier.predict_proba([text])[0]
    latency_ms = 1000 * (time.perf_counter() - start)
    k = int(np.argmax(probs))
    return Prediction(
        label=classifier.label_names[k],
        label_id=k,
        confidence=float(probs[k]),
        probs={n: float(p) for n, p in zip(classifier.label_names, probs, strict=True)},
        latency_ms=latency_ms,
    )


@dataclass(frozen=True)
class ModelInfo:
    """Size of a loaded model.

    Attributes:
        model_type: ``meta.json`` model type.
        size_mb: Checkpoint size on disk, in MiB.
        n_params: Number of parameters (torch weights, or the linear model's coefficients).
    """

    model_type: str
    size_mb: float
    n_params: int | None


def model_info(classifier: TextClassifier, directory: Path) -> ModelInfo:
    """Describe a loaded model and its checkpoint.

    Args:
        classifier: Loaded classifier.
        directory: Its checkpoint folder.

    Returns:
        Type, size on disk and parameter count.
    """
    n_params: int | None = None
    model = getattr(classifier, "model", None)
    if model is not None:
        n_params = count_parameters(model)
    else:
        final = getattr(getattr(classifier, "pipeline", None), "steps", [(None, None)])[-1][1]
        if hasattr(final, "coef_"):
            n_params = int(final.coef_.size + final.intercept_.size)
    return ModelInfo(classifier.model_type, dir_size_bytes(directory) / BYTES_PER_MB, n_params)


def word_diff(
    original: str, perturbed: str
) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """Mark the words that differ between two texts.

    Args:
        original: Text before the attack.
        perturbed: Text after the attack.

    Returns:
        ``(original words, perturbed words)``, each a list of ``(word, changed)``.
    """
    a, b = original.split(), perturbed.split()
    left: list[tuple[str, bool]] = []
    right: list[tuple[str, bool]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        left += [(w, tag != "equal") for w in a[i1:i2]]
        right += [(w, tag != "equal") for w in b[j1:j2]]
    return left, right


def diff_html(words: Sequence[tuple[str, bool]], css_class: str) -> str:
    """Render marked words as HTML, changed words wrapped in ``<span class=css_class>``.

    Args:
        words: ``(word, changed)`` pairs from :func:`word_diff`.
        css_class: Class of the highlight span.

    Returns:
        HTML-escaped text (user input never reaches the page as markup).
    """
    return " ".join(
        f'<span class="{css_class}">{html.escape(w)}</span>' if changed else html.escape(w)
        for w, changed in words
    )


@dataclass(frozen=True)
class AttackOutcome:
    """Result of one live attack.

    Attributes:
        attack: Recipe name.
        result: ``successful`` (prediction flipped) or ``failed``.
        original_text: Attacked text.
        perturbed_text: Adversarial text (successful) or the attack's last attempt (failed).
        orig_label: Prediction before the attack.
        orig_conf: Its probability.
        pert_label: Prediction on ``perturbed_text``.
        pert_conf: Its probability.
        n_words_changed: Words the attack changed.
        pct_words_perturbed: The same, as a percentage of the words.
        num_queries: Model queries used.
        query_budget: Budget the attack ran with.
        time_s: Wall-clock time of the attack.
    """

    attack: str
    result: str
    original_text: str
    perturbed_text: str
    orig_label: str
    orig_conf: float
    pert_label: str
    pert_conf: float
    n_words_changed: int
    pct_words_perturbed: float
    num_queries: int
    query_budget: int
    time_s: float


def run_live_attack(
    attack: Any,
    attack_name: str,
    classifier: TextClassifier,
    text: str,
    seed: int,
    suite: AttackSuiteConfig,
) -> AttackOutcome:
    """Attack the model's own prediction on one text.

    Args:
        attack: A ``textattack.Attack`` built by :func:`src.attacks.build_attack` around
            ``classifier``.
        attack_name: Recipe name (for display).
        classifier: The attacked model.
        text: Cleaned input.
        seed: Seed set before the attack.
        suite: Attack settings (query budget).

    Returns:
        The outcome.
    """
    from src.attacks import result_record

    label = int(classifier.predict([text])[0])
    set_seed(seed)
    attack.clear_cache()
    start = time.perf_counter()
    result = attack.attack(text, label)
    elapsed = time.perf_counter() - start
    rec = result_record(result, 0, -1, suite.query_budget, elapsed)
    names = classifier.label_names
    return AttackOutcome(
        attack=attack_name,
        result=rec["result"],
        original_text=rec["original_text"],
        perturbed_text=rec["perturbed_text"],
        orig_label=names[rec["orig_pred"]],
        orig_conf=rec["orig_conf"],
        pert_label=names[rec["pert_pred"]],
        pert_conf=rec["pert_conf"],
        n_words_changed=rec["n_words_changed"],
        pct_words_perturbed=rec["pct_words_perturbed"],
        num_queries=rec["num_queries"],
        query_budget=suite.query_budget,
        time_s=elapsed,
    )
