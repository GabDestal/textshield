"""Download SST-2 and AG News from the Hugging Face hub into data/raw/.

Each dataset is saved with ``DatasetDict.save_to_disk`` (Arrow format) so preprocessing reads
it back offline and byte-identically. Prints split sizes and class distribution.

Usage:
    python -m data.scripts.download_data --config configs/config.yaml --datasets sst2 ag_news
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Any

from models.utils import load_config, resolve_path, set_seed
from src.preprocessing import DATASET_SPECS, DatasetSpec


def summarize_splits(dataset: Any, spec: DatasetSpec) -> dict[str, dict[str, Any]]:
    """Compute size and class distribution for every split.

    Labels outside the known classes (e.g. SST-2's hidden test labels, ``-1``) are reported
    under ``"<unlabelled:-1>"`` rather than silently dropped.

    Args:
        dataset: Mapping split name -> split with a ``label`` column (HF DatasetDict works).
        spec: Dataset spec giving the label column and class names.

    Returns:
        ``{split: {"size": int, "classes": {class_name: count}}}``.
    """
    summary: dict[str, dict[str, Any]] = {}
    for split_name in dataset:
        labels = list(dataset[split_name][spec.label_column])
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
    """Fetch one dataset from the HF hub and save it under ``raw_dir/name``.

    Args:
        name: Dataset key in ``DATASET_SPECS``.
        raw_dir: Raw data directory (config value).

    Returns:
        The downloaded ``DatasetDict``.
    """
    from datasets import load_dataset

    spec = DATASET_SPECS[name]
    ds = load_dataset(spec.hf_path)
    ds.save_to_disk(str(resolve_path(raw_dir) / name))
    return ds


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description="Download datasets into data/raw/.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--datasets", nargs="+", default=list(DATASET_SPECS), choices=list(DATASET_SPECS)
    )
    args = parser.parse_args(argv)

    cfg = load_config(resolve_path(args.config))
    set_seed(cfg.seed)
    for name in args.datasets:
        ds = download(name, cfg.data.raw_dir)
        print(format_summary(name, summarize_splits(ds, DATASET_SPECS[name])))


if __name__ == "__main__":
    main()
