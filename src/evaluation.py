"""Metrics, bootstrap confidence intervals, McNemar tests, error-analysis export.

Phase 2: clean-classification metrics. Phase 3: robustness metrics over attacked examples
(TextAttack's definitions) and the model x attack summary table. Bootstrap CIs and McNemar tests
come in Phase 4.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

SUCCESS, FAILED, SKIPPED = "successful", "failed", "skipped"


def classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    label_names: Sequence[str],
) -> dict[str, Any]:
    """Accuracy, macro-F1 and a per-class precision/recall/F1 report.

    Args:
        y_true: Gold labels.
        y_pred: Predicted labels.
        label_names: Class names indexed by label id.

    Returns:
        ``{"accuracy", "macro_f1", "n", "per_class": {name: {precision, recall, f1, support}}}``.
    """
    labels = list(range(len(label_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(label_names),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in label_names
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "n": int(len(y_true)),
        "per_class": per_class,
    }


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1; 0.0 for a single value).

    Args:
        values: Numbers, e.g. one metric across seeds.

    Returns:
        ``(mean, std)``.
    """
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std


# --------------------------------------------------------------------------- robustness
def _mean_or_none(values: pd.Series) -> float | None:
    """Mean of a series, or ``None`` if it is empty (JSON-friendly, unlike NaN).

    Args:
        values: Numbers.

    Returns:
        The mean or ``None``.
    """
    return float(values.mean()) if len(values) else None


def attack_metrics(records: pd.DataFrame) -> dict[str, Any]:
    """Robustness metrics over one (model, attack, seed) run, following TextAttack.

    Examples the model already misclassifies are *skipped* (not attacked) and counted apart:
    they lower clean accuracy but are not attack successes.

    Args:
        records: One row per attacked example with columns ``result`` (successful / failed /
            skipped), ``num_queries``, ``pct_words_perturbed``, ``budget_exhausted`` and
            ``similarity`` (NaN unless successful).

    Returns:
        ``n``, counts, ``clean_accuracy`` = (n - skipped) / n, ``attack_success_rate`` =
        successful / (successful + failed), ``accuracy_under_attack`` = failed / n, plus the
        means over successful attacks of % words perturbed and similarity, the mean queries over
        attacked (non-skipped) examples, and failures that ran out of query budget.
    """
    n = len(records)
    res = records["result"]
    n_succ, n_fail, n_skip = (int((res == k).sum()) for k in (SUCCESS, FAILED, SKIPPED))
    if n_succ + n_fail + n_skip != n:
        raise ValueError(f"Unknown result types: {sorted(set(res) - {SUCCESS, FAILED, SKIPPED})}")
    succ = records[res == SUCCESS]
    attacked = records[res != SKIPPED]
    return {
        "n": n,
        "n_successful": n_succ,
        "n_failed": n_fail,
        "n_skipped": n_skip,
        "clean_accuracy": (n - n_skip) / n if n else None,
        "attack_success_rate": n_succ / (n_succ + n_fail) if n_succ + n_fail else None,
        "accuracy_under_attack": n_fail / n if n else None,
        "avg_pct_words_perturbed": _mean_or_none(succ["pct_words_perturbed"]),
        "avg_num_queries": _mean_or_none(attacked["num_queries"]),
        "avg_similarity": _mean_or_none(succ["similarity"].dropna()),
        "median_similarity": float(succ["similarity"].median()) if len(succ) else None,
        "n_failed_budget_exhausted": int(
            (records["budget_exhausted"].astype(bool) & (res == FAILED)).sum()
        ),
    }


def cosine_similarity_pairs(
    texts_a: Sequence[str], texts_b: Sequence[str], model_name: str, batch_size: int
) -> np.ndarray:
    """Cosine similarity of sentence-transformers embeddings, pair by pair.

    Args:
        texts_a: Original texts.
        texts_b: Adversarial texts (same length).
        model_name: sentence-transformers model name.
        batch_size: Encoding batch size.

    Returns:
        ``[n]`` cosine similarities.
    """
    if len(texts_a) != len(texts_b):
        raise ValueError("texts_a and texts_b must have the same length")
    if not len(texts_a):
        return np.zeros(0)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    kw = {"batch_size": batch_size, "normalize_embeddings": True, "convert_to_numpy": True}
    a = model.encode(list(texts_a), **kw)
    b = model.encode(list(texts_b), **kw)
    return (a * b).sum(axis=1)


ROBUSTNESS_METRICS: tuple[str, ...] = (
    "clean_accuracy",
    "accuracy_under_attack",
    "attack_success_rate",
    "avg_pct_words_perturbed",
    "avg_num_queries",
    "avg_similarity",
)


def collect_attack_runs(attack_root: str | Path) -> pd.DataFrame:
    """One row per finished attack run under ``<attack_root>/<model>/<attack>/<seed>/``.

    Args:
        attack_root: Usually ``results/attacks``.

    Returns:
        Columns ``model``, ``attack``, ``seed``, ``query_budget``, ``attack_subset_sha256``
        plus every scalar metric of :func:`attack_metrics`.
    """
    rows = []
    for path in sorted(Path(attack_root).glob("*/*/*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        run = m.get("run", {})
        rows.append(
            {
                "model": m["model"],
                "attack": m["attack"],
                "seed": m["seed"],
                "query_budget": run.get("query_budget"),
                "attack_subset_sha256": run.get("attack_subset_sha256"),
            }
            | {k: v for k, v in m["metrics"].items() if not isinstance(v, dict)}
        )
    return pd.DataFrame(rows)


def check_comparable(runs: pd.DataFrame) -> None:
    """Refuse to tabulate runs that did not face the same budget and the same examples.

    Args:
        runs: Output of :func:`collect_attack_runs`.

    Raises:
        ValueError: If query budgets or attack subsets differ between runs.
    """
    for col in ("query_budget", "attack_subset_sha256"):
        values = set(runs[col].dropna())
        if len(values) > 1 or runs[col].isna().any():
            raise ValueError(f"Runs are not comparable: {col} = {sorted(map(str, values))}")


def robustness_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and std (over seeds) of every robustness metric, per model x attack.

    Args:
        runs: Output of :func:`collect_attack_runs`.

    Returns:
        One row per (model, attack) with ``n_seeds`` and ``<metric>_mean`` / ``<metric>_std``.
    """
    rows = []
    for (model, attack), g in runs.groupby(["model", "attack"], sort=True):
        row: dict[str, Any] = {"model": model, "attack": attack, "n_seeds": len(g)}
        for metric in ROBUSTNESS_METRICS:
            vals = g[metric].dropna().astype(float)
            mean, std = mean_std(vals.tolist()) if len(vals) else (None, None)
            row[f"{metric}_mean"], row[f"{metric}_std"] = mean, std
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    """Write the robustness summary (derived from per-run results, so rebuilt every call).

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    import argparse

    parser = argparse.ArgumentParser(description="Summarize finished attack runs.")
    parser.add_argument("--attack-root", default="results/attacks")
    args = parser.parse_args(argv)
    from models.utils import resolve_path

    root = resolve_path(args.attack_root)
    runs = collect_attack_runs(root)
    check_comparable(runs)
    table = robustness_table(runs)
    runs.to_csv(root / "robustness_runs.csv", index=False)
    table.to_csv(root / "robustness_table.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
