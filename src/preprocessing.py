"""Text cleaning, dataset splits and the fixed attack subset.

Pipeline (per dataset), driven by ``configs/*.yaml``::

    data/raw/<name>/  (HF DatasetDict, written by data/scripts/download_data.py)
        -> clean text, drop empties / duplicates / train-test leakage
        -> stratified train/val split from the official train split (fixed split_seed)
        -> official labelled evaluation split becomes `test`
        -> seeded attack subset of `test`
    data/processed/<name>/{train,val,test}.parquet, attack_subset.csv, manifest.json

Model-specific tokenization is deliberately NOT done here: each model (TF-IDF, BiLSTM vocab,
DistilBERT/RoBERTa subword tokenizers) tokenizes at train time, so processed files stay raw text
that attacks can perturb.

Usage:
    python -m src.preprocessing --config configs/distilbert_sst2.yaml --datasets sst2 ag_news
"""

from __future__ import annotations

import argparse
import hashlib
import html
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from models.utils import DataConfig, config_to_dict, load_config, resolve_path, save_json

TEXT_COL = "text"
LABEL_COL = "label"
ID_COL = "orig_idx"


@dataclass(frozen=True)
class DatasetSpec:
    """How to fetch and interpret one HF dataset.

    Attributes:
        hf_path: Hugging Face hub id.
        text_column: Name of the raw text column.
        label_column: Name of the raw label column.
        train_split: Official split used for train (+ our validation carve-out).
        test_split: Official *labelled* split used as our test set.
        label_names: Class names, indexed by label id.
    """

    hf_path: str
    text_column: str
    label_column: str
    train_split: str
    test_split: str
    label_names: tuple[str, ...]


# SST-2's official test split has hidden labels (all -1), so the GLUE validation split (872)
# is the standard labelled test set; our validation set is carved out of train instead.
DATASET_SPECS: dict[str, DatasetSpec] = {
    "sst2": DatasetSpec(
        hf_path="stanfordnlp/sst2",
        text_column="sentence",
        label_column="label",
        train_split="train",
        test_split="validation",
        label_names=("negative", "positive"),
    ),
    "ag_news": DatasetSpec(
        hf_path="fancyzhx/ag_news",
        text_column="text",
        label_column="label",
        train_split="train",
        test_split="test",
        label_names=("World", "Sports", "Business", "Sci/Tech"),
    ),
}

# --------------------------------------------------------------------------- cleaning
_BARE_ENTITY = re.compile(r"(?<!&)#(\d+);")  # AG News: "Wall St.#39;s" (missing '&')
_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Conservatively normalise one text.

    Removes encoding/scraping artefacts only. Casing, punctuation, stop-words and negations are
    kept on purpose: they carry label signal ("not good") and are exactly what attacks perturb.

    Steps: Unicode NFKC; repair bare numeric entities (``#39;`` -> ``&#39;``); HTML-unescape;
    strip HTML tags; turn literal backslashes (AG News line breaks) into spaces; collapse
    whitespace.

    Args:
        text: Raw text.

    Returns:
        Cleaned text (possibly empty).
    """
    text = unicodedata.normalize("NFKC", text)
    text = _BARE_ENTITY.sub(r"&#\1;", text)
    text = html.unescape(text)
    text = _HTML_TAG.sub(" ", text)
    text = text.replace("\\", " ")
    return _WHITESPACE.sub(" ", text).strip()


def to_frame(split: Any, spec: DatasetSpec) -> pd.DataFrame:
    """Convert one HF split into a ``(orig_idx, text, label)`` DataFrame with cleaned text.

    Args:
        split: A ``datasets.Dataset`` (anything with ``to_pandas``) or a DataFrame.
        spec: The dataset spec giving column names.

    Returns:
        DataFrame with columns ``orig_idx``, ``text``, ``label``.
    """
    df = split if isinstance(split, pd.DataFrame) else split.to_pandas()
    out = pd.DataFrame(
        {
            ID_COL: np.arange(len(df)),
            TEXT_COL: df[spec.text_column].astype(str).map(clean_text),
            LABEL_COL: df[spec.label_column].astype(int),
        }
    )
    return out


def filter_frames(
    train: pd.DataFrame, test: pd.DataFrame, num_labels: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Drop empty texts, invalid labels, duplicate train texts and train/test leakage.

    Test is only filtered for empties/invalid labels (never deduplicated against train) so it
    stays comparable with published numbers; leakage is removed from the train side.

    Args:
        train: Cleaned official train frame.
        test: Cleaned official test frame.
        num_labels: Number of valid classes; labels outside ``[0, num_labels)`` are dropped.

    Returns:
        ``(train, test, stats)`` where ``stats`` counts what each step removed.
    """
    stats: dict[str, int] = {}

    def _valid(df: pd.DataFrame) -> pd.Series:
        return (df[TEXT_COL].str.len() > 0) & df[LABEL_COL].between(0, num_labels - 1)

    n = len(train)
    train = train[_valid(train)]
    stats["train_dropped_empty_or_invalid"] = n - len(train)

    n = len(test)
    test = test[_valid(test)]
    stats["test_dropped_empty_or_invalid"] = n - len(test)

    # Exact duplicates (SST-2 phrases repeat); keep first occurrence. A text appearing with two
    # different labels is kept once with its first label -- rare and reported in stats.
    n = len(train)
    conflicting = train.groupby(TEXT_COL)[LABEL_COL].nunique().gt(1).sum()
    train = train.drop_duplicates(subset=TEXT_COL, keep="first")
    stats["train_dropped_duplicates"] = n - len(train)
    stats["train_texts_with_conflicting_labels"] = int(conflicting)

    n = len(train)
    train = train[~train[TEXT_COL].isin(set(test[TEXT_COL]))]
    stats["train_dropped_test_leakage"] = n - len(train)

    return train.reset_index(drop=True), test.reset_index(drop=True), stats


def split_train_val(
    train: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation split.

    Args:
        train: Filtered training frame.
        val_fraction: Fraction to hold out, in (0, 1).
        seed: Split seed.

    Returns:
        ``(train, val)`` frames.

    Raises:
        ValueError: If ``val_fraction`` is outside (0, 1).
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    tr, va = train_test_split(
        train, test_size=val_fraction, random_state=seed, stratify=train[LABEL_COL]
    )
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def sample_attack_subset(test: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """Draw the fixed, seeded subset of test examples that every model is attacked on.

    Uses its own ``numpy.random.Generator`` so the result depends only on ``(test, size, seed)``
    and not on global RNG state or the training seed. Rows keep their ``test`` position in
    ``test_idx`` so attack results can be joined back to clean predictions.

    Args:
        test: The test frame.
        size: Requested subset size; capped at ``len(test)``.
        seed: Subset seed.

    Returns:
        Subset frame sorted by ``test_idx``, columns ``test_idx`` + the test columns.
    """
    n = min(size, len(test))
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(test), size=n, replace=False))
    subset = test.iloc[idx].copy()
    subset.insert(0, "test_idx", idx)
    return subset.reset_index(drop=True)


def _sha256_of_texts(df: pd.DataFrame) -> str:
    """Fingerprint a frame's (text, label) content, to detect silent changes between runs.

    Args:
        df: Frame with text and label columns.

    Returns:
        Hex SHA-256 digest.
    """
    h = hashlib.sha256()
    for text, label in zip(df[TEXT_COL], df[LABEL_COL], strict=True):
        h.update(f"{label}\t{text}\n".encode())
    return h.hexdigest()


def class_distribution(df: pd.DataFrame, label_names: tuple[str, ...]) -> dict[str, int]:
    """Count examples per class name.

    Args:
        df: Frame with a label column.
        label_names: Names indexed by label id.

    Returns:
        Mapping class name -> count (classes with zero examples included).
    """
    counts = df[LABEL_COL].value_counts()
    return {name: int(counts.get(i, 0)) for i, name in enumerate(label_names)}


def preprocess_dataset(
    name: str, raw: Any, data_cfg: DataConfig, out_dir: Path, force: bool = False
) -> dict[str, Any]:
    """Run the full pipeline for one dataset and write outputs.

    Args:
        name: Dataset key in ``DATASET_SPECS``.
        raw: Mapping split name -> HF Dataset (or DataFrame) with the raw columns.
        data_cfg: Data config (val fraction, split seed, subset size).
        out_dir: Output directory, e.g. ``data/processed/sst2``.
        force: Overwrite existing processed files. Off by default so the attack subset can't
            silently change under already-computed results.

    Returns:
        The manifest dict (also written to ``out_dir/manifest.json``).

    Raises:
        FileExistsError: If outputs exist and ``force`` is False.
    """
    spec = DATASET_SPECS[name]
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{out_dir} already processed; pass force=True / --force")
    out_dir.mkdir(parents=True, exist_ok=True)

    train = to_frame(raw[spec.train_split], spec)
    test = to_frame(raw[spec.test_split], spec)
    train, test, stats = filter_frames(train, test, len(spec.label_names))
    train, val = split_train_val(train, data_cfg.val_fraction, data_cfg.split_seed)
    subset = sample_attack_subset(test, data_cfg.attack_subset_size, data_cfg.split_seed)

    frames = {"train": train, "val": val, "test": test}
    for split_name, df in frames.items():
        df.to_parquet(out_dir / f"{split_name}.parquet", index=False)
    subset.to_csv(out_dir / "attack_subset.csv", index=False)

    manifest: dict[str, Any] = {
        "dataset": name,
        "hf_path": spec.hf_path,
        "label_names": list(spec.label_names),
        "data_config": config_to_dict(data_cfg),
        "filter_stats": stats,
        "sizes": {k: len(v) for k, v in frames.items()} | {"attack_subset": len(subset)},
        "class_distribution": {
            k: class_distribution(v, spec.label_names)
            for k, v in (frames | {"attack_subset": subset}).items()
        },
        "sha256": {k: _sha256_of_texts(v) for k, v in (frames | {"attack_subset": subset}).items()},
    }
    save_json(manifest, manifest_path, overwrite=True)
    return manifest


def load_processed(name: str, processed_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load processed splits and the attack subset for one dataset.

    Args:
        name: Dataset key.
        processed_dir: Root processed directory (config value).

    Returns:
        Mapping ``train``/``val``/``test``/``attack_subset`` -> DataFrame.
    """
    d = resolve_path(processed_dir) / name
    out = {s: pd.read_parquet(d / f"{s}.parquet") for s in ("train", "val", "test")}
    out["attack_subset"] = pd.read_csv(d / "attack_subset.csv", keep_default_na=False)
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: preprocess one or more downloaded datasets.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    from datasets import load_from_disk

    from models.utils import set_seed

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/distilbert_sst2.yaml")
    parser.add_argument("--datasets", nargs="+", default=None, help="default: config dataset")
    parser.add_argument("--force", action="store_true", help="overwrite processed outputs")
    args = parser.parse_args(argv)

    cfg = load_config(resolve_path(args.config))
    set_seed(cfg.seeds[0])  # nothing here uses global RNGs, but entry points always seed
    names = args.datasets or [cfg.data.dataset]
    for name in names:
        raw = load_from_disk(str(resolve_path(cfg.data.raw_dir) / name))
        out_dir = resolve_path(cfg.data.processed_dir) / name
        m = preprocess_dataset(name, raw, cfg.data, out_dir, force=args.force)
        print(f"\n=== {name} -> {out_dir}")
        print(f"filter: {m['filter_stats']}")
        for split, size in m["sizes"].items():
            print(f"  {split:>13}: {size:>7}  {m['class_distribution'][split]}")


if __name__ == "__main__":
    main()
