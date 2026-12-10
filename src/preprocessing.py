"""Text cleaning, dataset splits and the fixed attack subset.

Pipeline (per dataset), driven by ``configs/*.yaml``::

    data/raw/<name>/  (HF DatasetDict with roles train/[val]/test, columns text/label,
                       written by data/scripts/download_data.py from per-role sources)
        -> clean text, drop empties / invalid labels / duplicate train texts
        -> report verbatim overlaps between train, val and test, and remove leaked texts
           from train (val/test are never altered except val texts that are also in test)
        -> val = official labelled validation split if the dataset has one, else a stratified
           carve-out of train (fixed split_seed)
        -> seeded attack subset of test
    data/processed/<name>/{train,val,test}.parquet, attack_subset.csv, manifest.json

SST-2 split design (manifest v2): train = GLUE train (67k phrase-level examples), val = GLUE
validation (872 sentences), test = the labelled sentence-level SST-2 test set (1,821, from
``SetFit/sst2``; GLUE's own test labels are hidden). Val and test are full sentences, so
selection and reporting both happen on the sentence-level distribution.

Model-specific tokenization is deliberately NOT done here: each model (TF-IDF, BiLSTM vocab,
DistilBERT/RoBERTa subword tokenizers) tokenizes at train time, so processed files stay raw text
that attacks can perturb.

Usage:
    python -m src.preprocessing --datasets sst2 ag_news --force
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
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
ROLES: tuple[str, ...] = ("train", "val", "test")
MANIFEST_VERSION = 2  # v1: SST-2 val carved from train, GLUE validation used as test


@dataclass(frozen=True)
class SplitSource:
    """Where one split (role) comes from on the Hugging Face hub.

    Attributes:
        hf_path: Hub dataset id.
        split: Split name in that dataset.
        text_column: Raw text column.
        label_column: Raw label column.
    """

    hf_path: str
    split: str
    text_column: str
    label_column: str


@dataclass(frozen=True)
class DatasetSpec:
    """Sources of one dataset's train / val / test roles.

    Attributes:
        train: Training source.
        test: Labelled test source.
        val: Labelled validation source, or ``None`` to carve ``val_fraction`` out of train.
        label_names: Class names, indexed by label id.
    """

    train: SplitSource
    test: SplitSource
    val: SplitSource | None
    label_names: tuple[str, ...]

    def sources(self) -> dict[str, SplitSource]:
        """Role -> source for every role that has an official source."""
        out = {"train": self.train, "val": self.val, "test": self.test}
        return {k: v for k, v in out.items() if v is not None}


DATASET_SPECS: dict[str, DatasetSpec] = {
    "sst2": DatasetSpec(
        train=SplitSource("stanfordnlp/sst2", "train", "sentence", "label"),
        val=SplitSource("stanfordnlp/sst2", "validation", "sentence", "label"),
        # GLUE hides SST-2 test labels (-1); SetFit/sst2 ships the labelled sentence-level
        # test set in the same lowercased, tokenized format.
        test=SplitSource("SetFit/sst2", "test", "text", "label"),
        label_names=("negative", "positive"),
    ),
    "ag_news": DatasetSpec(
        train=SplitSource("fancyzhx/ag_news", "train", "text", "label"),
        val=None,  # no official validation split -> stratified carve-out of train
        test=SplitSource("fancyzhx/ag_news", "test", "text", "label"),
        label_names=("World", "Sports", "Business", "Sci/Tech"),
    ),
}

# --------------------------------------------------------------------------- cleaning
_BARE_ENTITY = re.compile(r"(?<!&)#(\d+);")  # AG News: "Wall St.#39;s" (missing '&')
_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")
# Penn-Treebank bracket tokens. SetFit's SST-2 test writes "-lrb- a -rrb-" where GLUE's train
# has "( a )"; normalising keeps train and test in the same surface form.
_PTB_BRACKETS = {"-lrb-": "(", "-rrb-": ")", "-lsb-": "[", "-rsb-": "]", "-lcb-": "{", "-rcb-": "}"}
_PTB_RE = re.compile("|".join(re.escape(k) for k in _PTB_BRACKETS), flags=re.IGNORECASE)


def clean_text(text: str) -> str:
    """Conservatively normalise one text.

    Removes encoding/scraping/format artefacts only. Casing, punctuation, stop-words and
    negations are kept on purpose: they carry label signal ("not good") and are exactly what
    attacks perturb.

    Steps: Unicode NFKC; repair bare numeric entities (``#39;`` -> ``&#39;``); HTML-unescape;
    strip HTML tags; PTB bracket tokens -> brackets; literal backslashes (AG News line breaks)
    -> spaces; collapse whitespace.

    Args:
        text: Raw text.

    Returns:
        Cleaned text (possibly empty).
    """
    text = unicodedata.normalize("NFKC", text)
    text = _BARE_ENTITY.sub(r"&#\1;", text)
    text = html.unescape(text)
    text = _HTML_TAG.sub(" ", text)
    text = _PTB_RE.sub(lambda m: _PTB_BRACKETS[m.group(0).lower()], text)
    text = text.replace("\\", " ")
    return _WHITESPACE.sub(" ", text).strip()


def to_frame(split: Any) -> pd.DataFrame:
    """Convert one raw split (columns ``text``, ``label``) into a cleaned DataFrame.

    Args:
        split: A ``datasets.Dataset`` (anything with ``to_pandas``) or a DataFrame.

    Returns:
        DataFrame with columns ``orig_idx``, ``text``, ``label``.
    """
    df = split if isinstance(split, pd.DataFrame) else split.to_pandas()
    return pd.DataFrame(
        {
            ID_COL: np.arange(len(df)),
            TEXT_COL: df[TEXT_COL].astype(str).map(clean_text),
            LABEL_COL: df[LABEL_COL].astype(int),
        }
    )


def _overlap(a: pd.DataFrame, b: pd.DataFrame) -> int:
    """Number of distinct texts of ``b`` that also appear verbatim in ``a``."""
    return int(b[TEXT_COL].drop_duplicates().isin(set(a[TEXT_COL])).sum())


def filter_frames(
    train: pd.DataFrame,
    test: pd.DataFrame,
    num_labels: int,
    val: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict[str, int]]:
    """Drop empties / invalid labels / duplicate train texts; report and remove leakage.

    Test is never deduplicated or altered beyond empties/invalid labels, so it stays comparable
    with published numbers. Train rows whose text appears verbatim in val or test are removed
    (leakage), and val rows that also appear in test are removed from val. Overlap counts are
    measured after cleaning and train dedup, before removal.

    Args:
        train: Cleaned official train frame.
        test: Cleaned official test frame.
        num_labels: Number of valid classes; labels outside ``[0, num_labels)`` are dropped.
        val: Cleaned official validation frame, if the dataset has one.

    Returns:
        ``(train, test, val, stats)``; ``stats`` counts what each step found/removed.
    """
    stats: dict[str, int] = {}

    def _valid(df: pd.DataFrame) -> pd.Series:
        return (df[TEXT_COL].str.len() > 0) & df[LABEL_COL].between(0, num_labels - 1)

    frames = {"train": train, "test": test} | ({"val": val} if val is not None else {})
    for role, df in list(frames.items()):
        n = len(df)
        frames[role] = df[_valid(df)]
        stats[f"{role}_dropped_empty_or_invalid"] = n - len(frames[role])
    train, test = frames["train"], frames["test"]
    val = frames.get("val")

    # Exact duplicates (SST-2 phrases repeat); keep first occurrence. A text appearing with two
    # different labels is kept once with its first label -- rare and reported in stats.
    n = len(train)
    stats["train_texts_with_conflicting_labels"] = int(
        train.groupby(TEXT_COL)[LABEL_COL].nunique().gt(1).sum()
    )
    train = train.drop_duplicates(subset=TEXT_COL, keep="first")
    stats["train_dropped_duplicates"] = n - len(train)

    stats["overlap_test_in_train"] = _overlap(train, test)
    held_out = set(test[TEXT_COL])
    if val is not None:
        stats["overlap_val_in_train"] = _overlap(train, val)
        stats["overlap_test_in_val"] = _overlap(val, test)
        n = len(val)
        val = val[~val[TEXT_COL].isin(set(test[TEXT_COL]))]
        stats["val_dropped_test_overlap"] = n - len(val)
        held_out |= set(val[TEXT_COL])

    n = len(train)
    train = train[~train[TEXT_COL].isin(held_out)]
    stats["train_dropped_eval_leakage"] = n - len(train)

    val = val.reset_index(drop=True) if val is not None else None
    return train.reset_index(drop=True), test.reset_index(drop=True), val, stats


def split_train_val(
    train: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation split (datasets without an official validation split).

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


def fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of a frame's (label, text) content, to detect silent data changes.

    Logged in the manifest and in every results JSON, so results can be tied to exact data.

    Args:
        df: Frame with text and label columns.

    Returns:
        Hex digest.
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
        raw: Mapping role (``train``/``val``/``test``) -> split with ``text``/``label`` columns.
        data_cfg: Data config (val fraction, split seed, subset size).
        out_dir: Output directory, e.g. ``data/processed/sst2``.
        force: Overwrite existing processed files. Off by default so the attack subset can't
            silently change under already-computed results.

    Returns:
        The manifest dict (also written to ``out_dir/manifest.json``).

    Raises:
        FileExistsError: If outputs exist and ``force`` is False.
        KeyError: If ``raw`` lacks a role the spec requires.
        ValueError: If a committed manifest exists without its outputs (a fresh clone: the
            parquet files are git-ignored) and the rebuilt splits do not match its hashes.
    """
    spec = DATASET_SPECS[name]
    manifest_path = out_dir / "manifest.json"
    outputs = [out_dir / f"{role}.parquet" for role in ("train", "val", "test")]
    outputs.append(out_dir / "attack_subset.csv")
    # A committed manifest without its outputs is a lock file: rebuild, then verify against it.
    expected: dict[str, Any] | None = None
    if manifest_path.exists() and not force:
        if all(p.exists() for p in outputs):
            raise FileExistsError(f"{out_dir} already processed; pass force=True / --force")
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = set(spec.sources()) - set(raw)
    if missing:
        raise KeyError(f"raw data for {name} lacks roles {sorted(missing)}; re-run download")
    val_raw = to_frame(raw["val"]) if spec.val is not None else None
    train, test, val, stats = filter_frames(
        to_frame(raw["train"]), to_frame(raw["test"]), len(spec.label_names), val_raw
    )
    if val is None:
        train, val = split_train_val(train, data_cfg.val_fraction, data_cfg.split_seed)
        val_origin = f"stratified {data_cfg.val_fraction:g} of train (seed {data_cfg.split_seed})"
    else:
        val_origin = "official validation split"
    subset = sample_attack_subset(test, data_cfg.attack_subset_size, data_cfg.split_seed)

    frames = {"train": train, "val": val, "test": test}
    everything = frames | {"attack_subset": subset}
    if expected is not None:
        got = {k: fingerprint(v) for k, v in everything.items()}
        drift = sorted(k for k, h in expected.get("sha256", {}).items() if got.get(k) != h)
        if drift:
            raise ValueError(
                f"{name}: rebuilt splits {drift} differ from {manifest_path} (upstream data "
                "changed?); results were computed on the committed splits. Pass --force to "
                "replace them anyway."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    for role, df in frames.items():
        df.to_parquet(out_dir / f"{role}.parquet", index=False)
    subset.to_csv(out_dir / "attack_subset.csv", index=False)
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": name,
        "sources": {role: vars(src) for role, src in spec.sources().items()},
        "val_origin": val_origin,
        "label_names": list(spec.label_names),
        "data_config": config_to_dict(data_cfg),
        "filter_stats": stats,
        "sizes": {k: len(v) for k, v in everything.items()},
        "class_distribution": {
            k: class_distribution(v, spec.label_names) for k, v in everything.items()
        },
        "sha256": {k: fingerprint(v) for k, v in everything.items()},
    }
    if expected is not None:
        return expected  # verified: the committed manifest stays byte-identical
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
    out = {s: pd.read_parquet(d / f"{s}.parquet") for s in ROLES}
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
        print(f"\n=== {name} -> {out_dir}  (manifest v{m['manifest_version']})")
        print(f"val: {m['val_origin']}")
        print(f"filter: {m['filter_stats']}")
        for split, size in m["sizes"].items():
            print(f"  {split:>13}: {size:>7}  {m['class_distribution'][split]}")


if __name__ == "__main__":
    main()
