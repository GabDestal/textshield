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


# --------------------------------------------------------------------------- labelling sheet
SHEET_COLUMNS = [
    "id",
    "source",
    "original",
    "adversarial",
    "gold_label",
    "similarity",
    "label_preserved",
    "error_type",
]
BACKTRANSLATION = "backtranslation"
PRESERVED_YES = {"yes", "y"}
PRESERVED_VALUES = PRESERVED_YES | {"no", "n", "unsure", "u"}


def similarity_bin(sims: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Index of each similarity's bin ``[e_i, e_i+1)``, the last bin closed; -1 outside.

    Args:
        sims: Similarities.
        edges: Increasing bin edges.

    Returns:
        Bin indices.
    """
    sims = np.asarray(sims, dtype=float)
    idx = np.searchsorted(edges, sims, side="right") - 1  # -1 below the first edge
    idx[sims == edges[-1]] = len(edges) - 2  # the last bin is closed
    idx[idx > len(edges) - 2] = -1  # above the last edge
    return idx


def allocate_attack_sample(
    models: Sequence[str], attacks: Sequence[str], n: int, rng: np.random.Generator
) -> dict[tuple[str, str], int]:
    """Split ``n`` sampled attacks over model x attack cells, as evenly as possible.

    Every cell gets ``n // cells``; the remainder goes round-robin over models (so models stay
    balanced: the comparison that matters), each extra to a random attack of that model.

    Args:
        models: Model experiments.
        attacks: Attack names.
        n: Total.
        rng: Random generator.

    Returns:
        Count per ``(model, attack)``.
    """
    alloc = {(m, a): n // (len(models) * len(attacks)) for m in models for a in attacks}
    extra: dict[str, list[str]] = {m: list(rng.permutation(attacks)) for m in models}
    for k in range(n - sum(alloc.values())):
        model = models[k % len(models)]
        alloc[(model, extra[model].pop())] += 1
    return alloc


def build_labelling_sheet(
    pool: pd.DataFrame,
    subset: pd.DataFrame,
    attack_examples: dict[tuple[str, str], pd.DataFrame],
    bins: Sequence[float],
    per_bin: int,
    n_attacks: int,
    label_names: Sequence[str],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample the manual-labelling sheet: tau-calibration candidates + successful attacks.

    Args:
        pool: Back-translation candidates (``subset_idx``, ``text``, ``similarity``, ``pivot``).
        subset: Attack subset (``text``, ``label``, ``test_idx``).
        attack_examples: ``examples.csv`` frames of the sampled seed, per ``(model, attack)``.
        bins: Calibration bin edges.
        per_bin: Candidates per bin.
        n_attacks: Successful attacks in total (stratified, see :func:`allocate_attack_sample`).
        label_names: Class names, indexed by label.
        seed: Sampling seed.

    Returns:
        ``(sheet, key)``. The sheet (shuffled, ids in row order) has :data:`SHEET_COLUMNS` and no
        model prediction. The key maps each id to its provenance (subset/test index, model,
        attack, pool row, exact similarity and calibration bin) for joining labels back later.

    Raises:
        ValueError: If a bin or cell has too few rows to sample from.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    pool_bin = similarity_bin(pool["similarity"].to_numpy(), bins)
    for b in range(len(bins) - 1):
        members = np.flatnonzero(pool_bin == b)
        if len(members) < per_bin:
            raise ValueError(f"bin {bins[b]}: {len(members)} candidates < {per_bin}")
        for r in sorted(rng.choice(members, per_bin, replace=False)):
            c = pool.iloc[r]
            orig = subset.iloc[int(c["subset_idx"])]
            rows.append(
                {
                    "source": BACKTRANSLATION,
                    "original": orig["text"],
                    "adversarial": c["text"],
                    "label": int(orig["label"]),
                    "similarity_exact": float(c["similarity"]),
                    "subset_idx": int(c["subset_idx"]),
                    "test_idx": int(orig["test_idx"]),
                    "model": "",
                    "attack": BACKTRANSLATION,
                    "pool_row": int(r),
                    "pivot": c["pivot"],
                    "calibration_bin": float(bins[b]),
                }
            )
    models = sorted({m for m, _ in attack_examples}, key=[m for m, _ in attack_examples].index)
    attacks = sorted({a for _, a in attack_examples}, key=[a for _, a in attack_examples].index)
    for (model, attack), k in allocate_attack_sample(models, attacks, n_attacks, rng).items():
        df = attack_examples[(model, attack)]
        succ = df[df["result"] == SUCCESS]
        if len(succ) < k:
            raise ValueError(f"{model}/{attack}: {len(succ)} successful attacks < {k}")
        for _, e in succ.iloc[sorted(rng.choice(len(succ), k, replace=False))].iterrows():
            rows.append(
                {
                    "source": f"{attack}:{model}",
                    "original": e["original_text"],
                    "adversarial": e["perturbed_text"],
                    "label": int(e["label"]),
                    "similarity_exact": float(e["similarity"]),
                    "subset_idx": int(e["subset_idx"]),
                    "test_idx": int(e["test_idx"]),
                    "model": model,
                    "attack": attack,
                    "pool_row": -1,
                    "pivot": "",
                    "calibration_bin": float("nan"),
                }
            )
    full = pd.DataFrame(rows).iloc[rng.permutation(len(rows))].reset_index(drop=True)
    full.insert(0, "id", [f"L{i + 1:03d}" for i in range(len(full))])
    sheet = pd.DataFrame(
        {
            "id": full["id"],
            "source": full["source"],
            "original": full["original"],
            "adversarial": full["adversarial"],
            "gold_label": [label_names[y] for y in full["label"]],
            "similarity": full["similarity_exact"].round(3),
            "label_preserved": "",
            "error_type": "",
        }
    )[SHEET_COLUMNS]
    key = full[
        ["id", "source", "subset_idx", "test_idx", "model", "attack", "pool_row", "pivot"]
        + ["similarity_exact", "calibration_bin"]
    ]
    return sheet, key


def select_tau(
    sheet: pd.DataFrame, key: pd.DataFrame, bins: Sequence[float], min_preservation: float
) -> tuple[float | None, pd.DataFrame]:
    """Pre-registered tau rule (``configs/attacks.yaml``, backtranslation section).

    Per calibration bin, preservation = #yes / #labelled ("unsure" counts as not preserved).
    tau = lower edge of the lowest bin that meets ``min_preservation`` while every higher bin
    meets it too; ``None`` if no bin does.

    Args:
        sheet: The labelled sheet (``id``, ``label_preserved``).
        key: The sheet's key (``id``, ``source``, ``calibration_bin``).
        bins: Calibration bin edges.
        min_preservation: The bar.

    Returns:
        ``(tau or None, per-bin table)``.

    Raises:
        ValueError: If a back-translation row is unlabelled or has an unknown value.
    """
    df = key.merge(sheet[["id", "label_preserved"]], on="id", validate="one_to_one")
    df = df[df["source"] == BACKTRANSLATION]
    values = df["label_preserved"].fillna("").astype(str).str.strip().str.lower()
    bad = df.loc[~values.isin(PRESERVED_VALUES), "id"].tolist()
    if bad:
        raise ValueError(f"label_preserved must be yes/no/unsure; check {bad[:10]}")
    df = df.assign(preserved=values.isin(PRESERVED_YES))
    table = (
        df.groupby("calibration_bin")["preserved"]
        .agg(n="size", n_preserved="sum", preservation="mean")
        .reindex([float(b) for b in bins[:-1]])
        .reset_index()
    )
    passes = (table["preservation"] >= min_preservation).to_numpy()
    tau = None
    for i in range(len(table)):
        if passes[i:].all():
            tau = float(table["calibration_bin"].iloc[i])
            break
    return tau, table.assign(passes=passes)


def export_labelling(out_dir: Path, attack_root: Path, attack_config: Path) -> None:
    """Write ``labelling.csv``, ``key.csv`` and ``README.md`` (refuses to overwrite).

    Args:
        out_dir: Output folder.
        attack_root: ``results/attacks``.
        attack_config: ``configs/attacks.yaml``.

    Raises:
        FileExistsError: If the sheet exists (it holds manual labels).
        ValueError: If the config has no labelling / backtranslation section.
    """
    from models.utils import load_attack_config, load_config, resolve_path
    from src.backtranslation import load_candidates
    from src.preprocessing import DATASET_SPECS, load_processed

    suite = load_attack_config(attack_config)
    lab, bt = suite.labelling, suite.backtranslation
    if lab is None or bt is None:
        raise ValueError(f"{attack_config} needs labelling and backtranslation sections")
    if (out_dir / "labelling.csv").exists():
        raise FileExistsError(f"{out_dir / 'labelling.csv'} exists and may hold labels")
    data = load_config(resolve_path(f"configs/{lab.models[0]}.yaml")).data
    subset = load_processed(data.dataset, data.processed_dir)["attack_subset"]
    pool = load_candidates(data.dataset, data.processed_dir, subset)
    examples = {
        (m, a): pd.read_csv(attack_root / m / a / str(lab.seed) / "examples.csv")
        for m in lab.models
        for a in lab.attacks
    }
    sheet, key = build_labelling_sheet(
        pool,
        subset,
        examples,
        bt.calibration_bins,
        bt.calibration_per_bin,
        lab.n_attacks,
        DATASET_SPECS[data.dataset].label_names,
        lab.seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out_dir / "labelling.csv", index=False, encoding="utf-8")
    key.to_csv(out_dir / "key.csv", index=False, encoding="utf-8")
    print(f"{len(sheet)} rows -> {out_dir}")


ERROR_TYPES = (
    "synonym_swap",
    "typo",
    "negation_flip",
    "named_entity",
    "semantic_drift",
    "paraphrase",
    "none",
)
_PRESERVED_CANON = {"y": "yes", "n": "no", "u": "unsure"}


def parse_labels(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Join the labelled sheet to its key and normalize the two label columns.

    Args:
        sheet: Labelled ``labelling.csv`` (``id``, ``label_preserved``, ``error_type``).
        key: Its ``key.csv`` (``id``, ``source``, ``model``, ``attack``, ``calibration_bin``).

    Returns:
        One row per sheet row: the key columns plus ``label_preserved`` (yes/no/unsure),
        ``error_types`` (list, main first) and ``error_type_main``. ``attack`` is
        ``backtranslation`` for calibration rows.

    Raises:
        ValueError: If a row is unlabelled or uses an unknown value or code.
    """
    df = key.merge(sheet[["id", "label_preserved", "error_type"]], on="id", validate="one_to_one")
    if len(df) != len(sheet):
        raise ValueError("sheet and key ids differ")
    lp = df["label_preserved"].fillna("").astype(str).str.strip().str.lower()
    lp = lp.replace(_PRESERVED_CANON)
    types = (
        df["error_type"]
        .fillna("")
        .astype(str)
        .str.lower()
        .map(lambda s: [t.strip() for t in s.split(";") if t.strip()])
    )
    bad = df.loc[~lp.isin(PRESERVED_VALUES) | (types.str.len() == 0), "id"].tolist()
    bad += [
        i for i, ts in zip(df["id"], types, strict=True) if any(t not in ERROR_TYPES for t in ts)
    ]
    if bad:
        raise ValueError(f"unlabelled or unknown label values in rows {sorted(set(bad))[:10]}")
    attack = df["attack"].where(df["source"] != BACKTRANSLATION, BACKTRANSLATION)
    return df.assign(
        attack=attack,
        label_preserved=lp,
        error_types=types,
        error_type_main=types.str[0],
    )


def error_analysis(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Error-analysis tables from :func:`parse_labels` output.

    Args:
        labels: Parsed labels.

    Returns:
        ``error_type_counts``: per attack (back-translation calibration candidates included as
        ``backtranslation``) and error type, rows whose main type it is (``n_main``) and rows
        that mention it at all (``n_any``).
        ``preservation_by_model_attack``: successful TextAttack attacks per model x attack (plus
        ``all`` margins), counts of yes / no / unsure and the label-preserved rate. Rows with
        ``label_preserved != yes`` are not adversarial examples.
    """
    long = labels.explode("error_types")
    any_counts = long.groupby(["attack", "error_types"]).size().rename("n_any")
    main_counts = labels.groupby(["attack", "error_type_main"]).size().rename("n_main")
    idx = pd.MultiIndex.from_product(
        [sorted(labels["attack"].unique()), list(ERROR_TYPES)], names=["attack", "error_type"]
    )
    counts = (
        pd.concat([main_counts.rename_axis(idx.names), any_counts.rename_axis(idx.names)], axis=1)
        .reindex(idx, fill_value=0)
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    att = labels[labels["source"] != BACKTRANSLATION]
    rows = []
    groups = [(m, a) for m in sorted(att["model"].unique()) for a in sorted(att["attack"].unique())]
    groups += [(m, "all") for m in sorted(att["model"].unique())]
    groups += [("all", a) for a in sorted(att["attack"].unique())] + [("all", "all")]
    for m, a in groups:
        g = att[((att["model"] == m) | (m == "all")) & ((att["attack"] == a) | (a == "all"))]
        vc = g["label_preserved"].value_counts()
        n = len(g)
        rows.append(
            {
                "model": m,
                "attack": a,
                "n": n,
                "n_yes": int(vc.get("yes", 0)),
                "n_no": int(vc.get("no", 0)),
                "n_unsure": int(vc.get("unsure", 0)),
                "label_preserved_rate": vc.get("yes", 0) / n if n else float("nan"),
            }
        )
    return {"error_type_counts": counts, "preservation_by_model_attack": pd.DataFrame(rows)}


def labels_sha256(sheet: pd.DataFrame) -> str:
    """Hash of the sheet's content (ids, texts and labels), independent of line endings.

    Args:
        sheet: ``labelling.csv`` read with ``keep_default_na=False``.

    Returns:
        Hex sha256.
    """
    import hashlib

    canon = (
        sheet.astype(str).apply(lambda c: c.str.strip()).to_csv(index=False, lineterminator="\n")
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def write_error_analysis(sheet_dir: Path, attack_config: Path) -> Path:
    """Compute the error analysis and tau calibration from a labelled sheet.

    Derived outputs (rebuilt on every call, like the robustness table); ``summary.json`` records
    the hash of the ``labelling.csv`` they came from, so stale outputs are detectable.

    Args:
        sheet_dir: Folder holding ``labelling.csv`` and ``key.csv``.
        attack_config: ``configs/attacks.yaml`` (calibration bins and bar).

    Returns:
        The output folder ``<sheet_dir>/error_analysis``.

    Raises:
        ValueError: If the config has no backtranslation section.
    """
    from models.utils import load_attack_config

    bt = load_attack_config(attack_config).backtranslation
    if bt is None:
        raise ValueError(f"{attack_config} has no backtranslation section")
    sheet = pd.read_csv(sheet_dir / "labelling.csv", keep_default_na=False, dtype=str)
    key = pd.read_csv(sheet_dir / "key.csv")
    labels = parse_labels(sheet, key)
    tables = error_analysis(labels)
    tau, calib = select_tau(sheet, key, bt.calibration_bins, bt.min_label_preservation)
    out = sheet_dir / "error_analysis"
    out.mkdir(exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    calib.to_csv(out / "tau_calibration.csv", index=False)
    labels.drop(columns=["error_types"]).to_csv(out / "labels_joined.csv", index=False)
    pres = tables["preservation_by_model_attack"]
    overall = pres[(pres["model"] == "all") & (pres["attack"] == "all")].iloc[0]
    summary = {
        "labelling_sha256": labels_sha256(sheet),
        "n_rows": len(sheet),
        "n_attack_rows": int(overall["n"]),
        "attack_label_preserved_rate": float(overall["label_preserved_rate"]),
        "tau_selected": tau,
        "tau_in_config": bt.tau,
        "min_label_preservation": bt.min_label_preservation,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"error analysis -> {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    """Write the robustness summary (derived from per-run results, so rebuilt every call).

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    import argparse

    parser = argparse.ArgumentParser(description="Summarize finished attack runs.")
    parser.add_argument("--attack-root", default="results/attacks")
    parser.add_argument("--attack-config", default="configs/attacks.yaml")
    parser.add_argument(
        "--export-labelling", default=None, metavar="DIR", help="write the labelling sheet"
    )
    parser.add_argument(
        "--error-analysis",
        default=None,
        metavar="DIR",
        help="summarize a labelled sheet folder (labelling.csv + key.csv)",
    )
    args = parser.parse_args(argv)
    from models.utils import resolve_path

    root = resolve_path(args.attack_root)
    if args.error_analysis:
        write_error_analysis(resolve_path(args.error_analysis), resolve_path(args.attack_config))
        return
    if args.export_labelling:
        export_labelling(
            resolve_path(args.export_labelling), root, resolve_path(args.attack_config)
        )
        return
    runs = collect_attack_runs(root)
    check_comparable(runs)
    table = robustness_table(runs)
    runs.to_csv(root / "robustness_runs.csv", index=False)
    table.to_csv(root / "robustness_table.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
