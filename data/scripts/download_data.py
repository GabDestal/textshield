"""Download SST-2 and AG News from the Hugging Face hub into data/raw/.

Each dataset is assembled from per-role sources (``src.preprocessing.DATASET_SPECS``): e.g.
SST-2 train/val come from GLUE (``stanfordnlp/sst2``) and the labelled test set from
``SetFit/sst2``. Only the text and label columns are kept, renamed to ``text``/``label``, and
saved as one ``DatasetDict`` (roles ``train``/[``val``]/``test``) with ``save_to_disk`` so
preprocessing reads it back offline and byte-identically. ``sources.json`` records provenance.
Prints split sizes and class distribution.

Usage:
    python -m data.scripts.download_data --datasets sst2 ag_news
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from typing import Any

from models.utils import load_config, resolve_path, set_seed
from src.preprocessing import DATASET_SPECS, LABEL_COL, TEXT_COL, DatasetSpec


def summarize_splits(dataset: Any, spec: DatasetSpec) -> dict[str, dict[str, Any]]:
    """Compute size and class distribution for every split.

    Labels outside the known classes (e.g. hidden test labels, ``-1``) are reported under
    ``"<unlabelled:-1>"`` rather than silently dropped.

    Args:
        dataset: Mapping split name -> split with a ``label`` column (HF DatasetDict works).
        spec: Dataset spec giving the class names.

    Returns:
        ``{split: {"size": int, "classes": {class_name: count}}}``.
    """
    summary: dict[str, dict[str, Any]] = {}
    for split_name in dataset:
        labels = list(dataset[split_name][LABEL_COL])
        counts = Counter(labels)
        classes: dict[str, int] = {}
        for label, count in sorted(counts.items()):
            if 0 <= label < len(spec.label_names):
                classes[spec.label_names[label]] = count
            else:
                classes[f"<unlabelled:{label}>"] = count
        summary[split_name] = {"size": len(labels), "classes": classes}
    return summary


def format_summary(name: str, summary: dict[str, dict[str, Any]]) -> str:
    """Render a summary as a readable table.

    Args:
        name: Dataset key.
        summary: Output of :func:`summarize_splits`.

    Returns:
        Multi-line string.
    """
    lines = [f"=== {name}"]
    for split_name, info in summary.items():
        total = info["size"]
        dist = ", ".join(f"{cls}={n} ({n / total:.1%})" for cls, n in info["classes"].items())
        lines.append(f"  {split_name:>10}: {total:>7}  |  {dist}")
    return "\n".join(lines)


def download(name: str, raw_dir: str) -> Any:
    """Fetch every role of one dataset and save it under ``raw_dir/name``.

    Args:
        name: Dataset key in ``DATASET_SPECS``.
        raw_dir: Raw data directory (config value).

    Returns:
        The assembled ``DatasetDict`` (roles -> ``text``/``label`` splits).
    """
    from datasets import DatasetDict, load_dataset

    spec = DATASET_SPECS[name]
    roles = {}
    for role, src in spec.sources().items():
        ds = load_dataset(src.hf_path, split=src.split)
        ds = ds.select_columns([src.text_column, src.label_column])
        if src.text_column != TEXT_COL:
            ds = ds.rename_column(src.text_column, TEXT_COL)
        if src.label_column != LABEL_COL:
            ds = ds.rename_column(src.label_column, LABEL_COL)
        roles[role] = ds
    dd = DatasetDict(roles)
    out = resolve_path(raw_dir) / name
    if out.exists():  # raw data is fully reproducible from the hub
        shutil.rmtree(out)
    dd.save_to_disk(str(out))
    (out / "sources.json").write_text(
        json.dumps({r: vars(s) for r, s in spec.sources().items()}, indent=2), encoding="utf-8"
    )
    return dd


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description="Download datasets into data/raw/.")
    parser.add_argument("--config", default="configs/distilbert_sst2.yaml")
    parser.add_argument(
        "--datasets", nargs="+", default=list(DATASET_SPECS), choices=list(DATASET_SPECS)
    )
    args = parser.parse_args(argv)

    cfg = load_config(resolve_path(args.config))
    set_seed(cfg.seeds[0])
    for name in args.datasets:
        ds = download(name, cfg.data.raw_dir)
        print(format_summary(name, summarize_splits(ds, DATASET_SPECS[name])))


if __name__ == "__main__":
    main()
