"""Small validation-only hyperparameter grid (one parameter, one seed).

Usage:
    python -m src.tuning --config configs/tfidf_logreg_sst2.yaml
    python -m src.tuning --config configs/distilbert_sst2.yaml --seed 42

Each grid value is a full training run with ``evaluate_test=False``: the test set is never
touched during selection. Finished grid points are reused (resume after a disconnect).
Outputs ``results/<experiment>/tuning/grid.{csv,json}`` plus one ``metrics.json`` per value.
The chosen value is then written into the config (with a pointer to the grid), so the final
3-seed runs are fully specified by the committed config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from models.utils import (
    ExperimentConfig,
    config_to_dict,
    get_device,
    hardware_info,
    load_config,
    override_config,
    resolve_path,
    save_json,
)
from src.preprocessing import fingerprint, load_processed
from src.training import finished_run_matches, run_training


def run_grid(
    cfg: ExperimentConfig,
    seed: int,
    results_root: Path,
    checkpoint_root: Path,
    device: str | None = None,
    splits: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Train one model per grid value and collect validation metrics.

    Per-point results are immutable: a finished point is reused, never retrained, so the grid can
    be resumed after a disconnect or extended by adding a value to the config. ``grid.csv`` /
    ``grid.json`` are a summary derived from those per-point results and are rebuilt each call.

    Args:
        cfg: Experiment config with a ``tuning`` section.
        seed: Seed shared by every grid point (so only the hyperparameter varies).
        results_root: Root results directory.
        checkpoint_root: Root checkpoint directory.
        device: Device override.
        splits: Pre-loaded splits (tests); default reads ``data/processed``.

    Returns:
        Grid table sorted by validation selection metric (best first).

    Raises:
        ValueError: If the config has no ``tuning`` section.
        RuntimeError: If a reused grid point was trained on different data or config.
    """
    if cfg.tuning is None:
        raise ValueError(f"{cfg.experiment_name}: config has no `tuning` section")
    param = cfg.tuning.param
    out_dir = results_root / cfg.experiment_name / "tuning"
    metric = cfg.training.selection_metric if cfg.training else "accuracy"
    splits = splits or load_processed(cfg.data.dataset, cfg.data.processed_dir)
    data_sha = {r: fingerprint(splits[r]) for r in ("train", "val")}  # test is never touched

    rows: list[dict[str, Any]] = []
    for value in cfg.tuning.values:
        tag = f"{param.split('.')[-1]}={value:g}"
        run_dir = out_dir / tag / str(seed)
        point_cfg = override_config(cfg, param, value)
        if finished_run_matches(run_dir, point_cfg):  # resume: finished points are reused
            m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            if m.get("data_sha256", {}) != data_sha:
                raise RuntimeError(f"{run_dir} was trained on different data; archive it first")
            print(f"[{cfg.experiment_name}] {tag}: reusing finished run {run_dir}")
        else:
            m = run_training(
                point_cfg,
                seed,
                results_dir=run_dir,
                ckpt_dir=checkpoint_root / cfg.experiment_name / "tuning" / tag / str(seed),
                evaluate_test=False,
                device=device,
                splits=splits,
            )
        rows.append(
            {
                "param": param,
                "value": value,
                "seed": seed,
                "val_accuracy": m["val"]["accuracy"],
                "val_macro_f1": m["val"]["macro_f1"],
                "best_epoch": m["train"]["best"].get("epoch"),
                "train_time_s": m["train"]["train_time_s"],
                "hardware": m["hardware"]["gpu"] or m["hardware"]["cpu"],
            }
        )

    grid = pd.DataFrame(rows).sort_values(f"val_{metric}", ascending=False, kind="stable")
    grid.to_csv(out_dir / "grid.csv", index=False)
    save_json(
        {
            "param": param,
            "selection_metric": f"val_{metric}",
            "best_value": grid.iloc[0]["value"],
            "seed": seed,
            "hardware": hardware_info(get_device(device)),
            "total_train_time_s": float(grid["train_time_s"].sum()),
            "base_config": config_to_dict(cfg),
            "grid": grid.to_dict(orient="records"),
        },
        out_dir / "grid.json",
        overwrite=True,  # derived summary; per-point results are never overwritten
    )
    return grid


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description="Validation grid search for one parameter.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="default: first config seed")
    parser.add_argument("--device", default=None)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    args = parser.parse_args(argv)

    cfg = load_config(resolve_path(args.config))
    seed = args.seed if args.seed is not None else cfg.seeds[0]
    grid = run_grid(
        cfg, seed, resolve_path(args.results_root), resolve_path(args.checkpoint_root), args.device
    )
    print(grid.to_string(index=False))


if __name__ == "__main__":
    main()
