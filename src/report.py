"""Phase 7: report figures (``report/figures/``) and ``report/numbers.md``, from results files.

Nothing here computes new results: every number is read from a results/config file and every
table in ``numbers.md`` names the file it comes from, so the report can cite it. Run after
``python -m src.evaluation`` (robustness table), ``--defense-report`` and ``python -m
src.analysis``. Usage: ``python -m src.report [--config configs/analysis.yaml]``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.utils import AnalysisConfig, ReportStyleConfig

METRIC_ORDER = ("clean", "deepwordbug", "textfooler", "pwws", "backtranslation")
AT_LABELS = ("AT-2.5", "AT-5", "AT-10")


# --------------------------------------------------------------------------- formatting
def fmt(x: Any, digits: int = 1, scale: float = 1.0, signed: bool = False) -> str:
    """Format a number for a markdown table (``—`` for missing).

    Args:
        x: Value.
        digits: Decimals.
        scale: Multiplier (100 for percentages).
        signed: Show ``+`` on positive values.

    Returns:
        The formatted string.
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)) and scale == 1.0:
        return f"{int(x):,}"
    if isinstance(x, (int, float, np.floating, np.integer)):
        return f"{float(x) * scale:{'+' if signed else ''},.{digits}f}"
    return str(x)


def pm(mean: Any, std: Any, scale: float = 100.0, digits: int = 1) -> str:
    """``mean ± std`` (percent by default).

    Args:
        mean: Mean.
        std: Standard deviation.
        scale: Multiplier.
        digits: Decimals.

    Returns:
        The formatted string.
    """
    if fmt(mean) == "—":
        return "—"
    return f"{fmt(mean, digits, scale)} ± {fmt(std, digits, scale)}"


def ci(lo: Any, hi: Any, scale: float = 100.0, signed: bool = False) -> str:
    """``[lo, hi]`` interval.

    Args:
        lo: Lower bound.
        hi: Upper bound.
        scale: Multiplier.
        signed: Show signs.

    Returns:
        The formatted string.
    """
    return f"[{fmt(lo, 1, scale, signed)}, {fmt(hi, 1, scale, signed)}]"


def md_table(rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> str:
    """A GitHub markdown table from already formatted rows.

    Args:
        rows: One dict per row (values are converted with ``str``).
        columns: Column order (default: keys of the first row).

    Returns:
        The table, or ``_(no rows)_``.
    """
    if not rows:
        return "_(no rows)_"
    cols = list(columns or rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += [
        "| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |" for r in rows
    ]
    return "\n".join(lines)


def section(title: str, body: str, sources: Sequence[str]) -> str:
    """A numbers.md section: heading, content, then its source files.

    Args:
        title: Heading.
        body: Markdown content.
        sources: Repo-relative files the numbers come from.

    Returns:
        The section text.
    """
    src = ", ".join(f"`{s}`" for s in sources)
    return f"## {title}\n\nSource: {src}\n\n{body}\n"


# --------------------------------------------------------------------------- loading
class Results:
    """Read-only access to every results file the report uses.

    Args:
        cfg: Analysis config.
        root: Repository root.
    """

    def __init__(self, cfg: AnalysisConfig, root: Path) -> None:
        """Load the derived tables (robustness, defenses, analysis, labels)."""
        from src.analysis import defended_experiments

        self.cfg, self.root = cfg, root
        self.attack_root = root / "results" / "attacks"
        self.analysis = root / cfg.out_dir
        self.labels = root / "results" / "labelling" / f"{cfg.dataset}_seed42" / "error_analysis"
        self.robustness = pd.read_csv(self.attack_root / "robustness_table.csv")
        self.runs = pd.read_csv(self.attack_root / "robustness_runs.csv")
        self.defense = pd.read_csv(root / "results" / "defenses" / cfg.dataset / "comparisons.csv")
        self.defended = defended_experiments(root / "configs")
        self.names = {m.experiment: m.name for m in cfg.models}
        self.attack_names = {a.key: a.name for a in cfg.attacks} | {"clean": "Clean"}
        self.colors = {m.experiment: cfg.report.palette[i] for i, m in enumerate(cfg.models)}

    def csv(self, rel: str) -> pd.DataFrame:
        """Read a CSV under the repository.

        Args:
            rel: Repo-relative path.

        Returns:
            The table.
        """
        return pd.read_csv(self.root / rel)

    def train_metrics(self, experiment: str) -> list[dict[str, Any]]:
        """Training ``metrics.json`` of every seed.

        Args:
            experiment: Experiment name.

        Returns:
            One dict per seed, in seed order.
        """
        return [
            json.loads(
                (self.root / "results" / experiment / str(s) / "metrics.json").read_text("utf-8")
            )
            for s in self.cfg.seeds
        ]

    def tau_curves(self) -> pd.DataFrame:
        """Back-translation ASR / accuracy vs τ, per model and seed (clean models).

        Returns:
            Columns ``model``, ``seed``, ``tau``, ``attack_success_rate``,
            ``accuracy_under_attack``.
        """
        rows = []
        for m in self.cfg.models:
            for s in self.cfg.seeds:
                path = self.attack_root / m.experiment / "backtranslation" / str(s) / "metrics.json"
                curve = json.loads(path.read_text("utf-8"))["metrics"]["tau_curve"]
                rows += [{"model": m.experiment, "seed": s} | point for point in curve]
        return pd.DataFrame(rows)

    def rel(self, path: Path) -> str:
        """Repo-relative POSIX path.

        Args:
            path: Absolute path.

        Returns:
            The relative path string (the absolute one if outside the repository).
        """
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()


# --------------------------------------------------------------------------- figures
def _style(rc: ReportStyleConfig) -> None:
    """Apply the report style (recessive axes and grid, text in ink colors).

    Args:
        rc: Report style config.
    """
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.size": rc.font_size,
            "axes.titlesize": rc.font_size + 1,
            "axes.labelsize": rc.font_size,
            "xtick.labelsize": rc.font_size - 1,
            "ytick.labelsize": rc.font_size - 1,
            "legend.fontsize": rc.font_size - 1,
            "legend.frameon": False,
            "text.color": rc.ink,
            "axes.labelcolor": rc.ink_secondary,
            "axes.edgecolor": rc.grid,
            "xtick.color": rc.ink_secondary,
            "ytick.color": rc.ink_secondary,
            "axes.grid": True,
            "grid.color": rc.grid,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
        }
    )


def _save(fig: Any, out: Path, name: str, dpi: int) -> Path:
    """Save and close a figure.

    Args:
        fig: Matplotlib figure.
        out: Folder.
        name: File stem.
        dpi: Resolution.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def fig_robustness_heatmap(r: Results, out: Path) -> Path:
    """Accuracy (clean and under each attack) per clean model, seed means, as an annotated heatmap.

    Args:
        r: Results.
        out: Figure folder.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    rc = r.cfg.report
    models = [m.experiment for m in r.cfg.models]
    rob = r.robustness.set_index(["model", "attack"])
    cols = list(METRIC_ORDER)
    vals = np.array(
        [
            [
                100
                * (
                    rob.loc[(m, "deepwordbug"), "clean_accuracy_mean"]
                    if c == "clean"
                    else rob.loc[(m, c), "accuracy_under_attack_mean"]
                )
                for c in cols
            ]
            for m in models
        ]
    )
    stds = np.array(
        [
            [
                100
                * (
                    rob.loc[(m, "deepwordbug"), "clean_accuracy_std"]
                    if c == "clean"
                    else rob.loc[(m, c), "accuracy_under_attack_std"]
                )
                for c in cols
            ]
            for m in models
        ]
    )
    cmap = LinearSegmentedColormap.from_list("seq", rc.sequential)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.imshow(vals, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.grid(False)
    for i in range(len(models)):
        for j in range(len(cols)):
            dark = vals[i, j] > 55
            ax.text(
                j,
                i,
                f"{vals[i, j]:.1f}\n± {stds[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=rc.font_size - 1,
                color="white" if dark else rc.ink,
            )
    ax.set_xticks(
        range(len(cols)), [r.attack_names[c] + (" (subset)" if c == "clean" else "") for c in cols]
    )
    ax.set_yticks(range(len(models)), [r.names[m] for m in models])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        "Accuracy (%) on the 500-example attack subset: clean and under each attack, mean ± std, "
        "3 seeds",
        loc="left",
        fontsize=rc.font_size,
    )
    return _save(fig, out, "fig1_robustness_table", rc.dpi)


def fig_valid_asr(r: Results, out: Path) -> Path:
    """Raw vs valid ASR per model, one panel per attack with a label-preservation rate.

    Args:
        r: Results.
        out: Figure folder.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt

    rc = r.cfg.report
    rob = r.robustness.set_index(["model", "attack"])
    attacks = [
        a.key
        for a in r.cfg.attacks
        if not np.isnan(rob.xs(a.key, level="attack")["label_preservation_rate"]).all()
    ]
    models = [m.experiment for m in r.cfg.models]
    fig, axes = plt.subplots(1, len(attacks), figsize=(2.3 * len(attacks), 2.9), sharey=True)
    w = 0.7
    for ax, a in zip(np.atleast_1d(axes), attacks, strict=True):
        for i, m in enumerate(models):
            raw = 100 * rob.loc[(m, a), "attack_success_rate_mean"]
            valid = 100 * rob.loc[(m, a), "valid_attack_success_rate_mean"]
            c = r.colors[m]
            if raw - valid > 0.5:  # outline = raw ASR, fill = valid ASR
                ax.bar(i, raw, w, facecolor="white", edgecolor=c, linewidth=1.5)
                ax.bar(i, valid, w - 0.12, color=c, linewidth=0)
            else:  # every success kept the label: one bar
                ax.bar(i, valid, w, color=c, linewidth=0)
            ax.text(
                i,
                raw + 1.5,
                f"{raw:.0f}",
                ha="center",
                va="bottom",
                fontsize=rc.font_size - 2,
                color=rc.ink_secondary,
            )
            if raw - valid > 6:
                ax.text(
                    i,
                    valid - 2,
                    f"{valid:.0f}",
                    ha="center",
                    va="top",
                    fontsize=rc.font_size - 2,
                    color="white",
                )
        rate = rob.loc[(models[0], a), "label_preservation_rate"]
        ax.set_title(
            f"{r.attack_names[a]}\nlabel preserved: {100 * rate:.0f}%", fontsize=rc.font_size
        )
        ax.set_xticks(
            range(len(models)),
            [r.names[m].replace(" + ", "+\n").replace("-base", "") for m in models],
            fontsize=rc.font_size - 2,
        )
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 110)
    np.atleast_1d(axes)[0].set_ylabel("Attack success rate (%)")
    fig.suptitle(
        "Raw ASR (outline) vs valid ASR (filled) = ASR × label-preservation rate of the manual "
        "labels",
        x=0.01,
        ha="left",
        fontsize=rc.font_size,
    )
    fig.tight_layout()
    return _save(fig, out, "fig2_valid_asr", rc.dpi)


def fig_at_ratio(r: Results, out: Path) -> Path:
    """Accuracy vs adversarial-training ratio (0, 2.5, 5, 10%) with 95% bootstrap CIs.

    Args:
        r: Results.
        out: Figure folder.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rc = r.cfg.report
    at = r.defended[r.defended["label"].isin(AT_LABELS)]
    cleans = [m.experiment for m in r.cfg.models if m.experiment in set(at["clean"])]
    fig, axes = plt.subplots(1, len(METRIC_ORDER), figsize=(7.4, 2.5))
    for ax, metric in zip(axes, METRIC_ORDER, strict=True):
        for clean in cleans:
            sub = at[at["clean"] == clean].sort_values("ratio")
            d = r.defense[
                (r.defense["metric"] == metric) & r.defense["defended"].isin(sub["defended"])
            ]
            d = d.set_index("defended").loc[sub["defended"]]
            x = [0.0, *(100 * sub["ratio"]).tolist()]
            y = 100 * np.array([d["clean_acc"].iloc[0], *d["defended_acc"]])
            lo = 100 * np.array([d["clean_lo"].iloc[0], *d["defended_lo"]])
            hi = 100 * np.array([d["clean_hi"].iloc[0], *d["defended_hi"]])
            c = r.colors[clean]
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.plot(
                x,
                y,
                color=c,
                marker="o",
                markersize=5,
                label=r.names[clean] if metric == "clean" else None,
            )
            sig = [False, *d["significant"].tolist()]
            ax.scatter(
                [xi for xi, s in zip(x, sig, strict=True) if s],
                [yi for yi, s in zip(y, sig, strict=True) if s],
                s=60,
                facecolor="none",
                edgecolor=rc.ink,
                linewidth=1,
                zorder=5,
            )
        ax.set_title(r.attack_names[metric], fontsize=rc.font_size)
        ax.set_xticks([0, 2.5, 5, 10], ["0", "2.5", "5", "10"])
        ax.set_xlabel("AT ratio (%)")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(loc="upper right", ncol=len(cleans), bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(
        "Accuracy vs AT ratio (0 = clean model), 95% CI band; ringed = Holm-significant",
        x=0.01,
        ha="left",
        fontsize=rc.font_size,
    )
    fig.tight_layout()
    return _save(fig, out, "fig3_at_ratio_curve", rc.dpi)


def fig_tau(r: Results, out: Path) -> Path:
    """Back-translation ASR vs τ per model, and label preservation per similarity bin.

    Args:
        r: Results.
        out: Figure folder.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt

    from models.utils import load_attack_config

    rc = r.cfg.report
    bt = load_attack_config(r.root / "configs" / "attacks.yaml").backtranslation
    curves = (
        r.tau_curves()
        .groupby(["model", "tau"], sort=True)["attack_success_rate"]
        .mean()
        .reset_index()
    )
    cal = pd.read_csv(r.labels / "tau_calibration.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 2.9), gridspec_kw={"width_ratios": [1.3, 1]})
    for m in r.cfg.models:
        g = curves[curves["model"] == m.experiment]
        a1.plot(
            g["tau"],
            100 * g["attack_success_rate"],
            marker="o",
            markersize=4,
            color=r.colors[m.experiment],
            label=m.name,
        )
    a1.axvline(bt.tau, color=rc.neutral, linestyle="--", linewidth=1)
    a1.text(
        bt.tau + 0.004,
        a1.get_ylim()[0] + 0.5,
        f"τ = {bt.tau:.2f} (selected)",
        va="bottom",
        fontsize=rc.font_size - 2,
        color=rc.ink_secondary,
    )
    a1.set_xlabel("Similarity threshold τ")
    a1.set_ylabel("Back-translation ASR (%)")
    a1.set_title("ASR vs τ (mean of 3 seeds)", fontsize=rc.font_size, loc="left")
    a1.legend(fontsize=rc.font_size - 2)
    edges = bt.calibration_bins
    labels = [f"[{lo:.2f}, {hi:.2f})" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    rate = 100 * cal["preservation"].to_numpy()
    a2.bar(range(len(rate)), rate, 0.7, color=rc.palette[0])
    for i, (v, k, n) in enumerate(zip(rate, cal["n_preserved"], cal["n"], strict=True)):
        a2.text(
            i, v - 2, f"{k}/{n}", ha="center", va="top", color="white", fontsize=rc.font_size - 2
        )
    a2.axhline(100 * bt.min_label_preservation, color=rc.ink, linestyle="--", linewidth=1)
    a2.set_xticks(range(len(rate)), labels, rotation=20, fontsize=rc.font_size - 2)
    a2.set_ylim(50, 108)
    a2.set_ylabel("Label preserved (%)")
    a2.set_xlabel("Similarity bin (manual labels, 20 per bin)")
    a2.set_title(
        f"τ calibration (dashed: rule ≥ {100 * bt.min_label_preservation:.0f}% preserved)",
        fontsize=rc.font_size,
        loc="left",
    )
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, out, "fig4_tau_curve", rc.dpi)


def fig_error_types(r: Results, out: Path) -> Path:
    """Main error type of the manually labelled examples, per attack (stacked shares).

    Args:
        r: Results.
        out: Figure folder.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt

    from src.evaluation import ERROR_TYPES

    rc = r.cfg.report
    counts = pd.read_csv(r.labels / "error_type_counts.csv")
    pres = pd.read_csv(r.labels / "preservation_by_model_attack.csv")
    pres = pres[pres["model"] == "all"].set_index("attack")
    cal = pd.read_csv(r.labels / "tau_calibration.csv")
    attacks = [a.key for a in r.cfg.attacks]
    used = [t for t in ERROR_TYPES if counts.loc[counts["error_type"] == t, "n_main"].sum() > 0]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, a in enumerate(attacks):
        g = counts[counts["attack"] == a].set_index("error_type")["n_main"]
        total, left = g.sum(), 0.0
        for k, t in enumerate(used):
            share = 100 * g.get(t, 0) / total
            if share > 0:
                ax.barh(
                    i,
                    share,
                    left=left,
                    height=0.62,
                    color=rc.palette[k],
                    edgecolor="white",
                    linewidth=2,
                )
                if share >= 8:
                    ax.text(
                        left + share / 2,
                        i,
                        f"{g.get(t, 0)}",
                        ha="center",
                        va="center",
                        fontsize=rc.font_size - 2,
                        color="white" if k in (0, 5, 6) else rc.ink,
                    )
                left += share
        if a in pres.index:
            p = pres.loc[a]
            note = f"n = {total}, label kept {int(p['n_yes'])}/{int(p['n'])}"
        else:
            kept, n_cal = int(cal["n_preserved"].sum()), int(cal["n"].sum())
            note = f"n = {total} candidates, label kept {kept}/{n_cal}"
        ax.text(101, i, note, va="center", fontsize=rc.font_size - 2, color=rc.ink_secondary)
    from matplotlib.patches import Patch

    handles = [Patch(color=rc.palette[k], label=t.replace("_", " ")) for k, t in enumerate(used)]
    ax.legend(
        handles=handles,
        ncol=len(used),
        loc="upper left",
        bbox_to_anchor=(0, -0.18),
        fontsize=rc.font_size - 2,
        handlelength=1,
    )
    ax.set_yticks(
        range(len(attacks)),
        [
            r.attack_names[a] + ("\n(calibration)" if a == "backtranslation" else "")
            for a in attacks
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of labelled examples (%), main error type")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Error types of successful attacks (seed 42, 100 labels) and back-translation candidates "
        "(100)",
        loc="left",
        fontsize=rc.font_size,
    )
    return _save(fig, out, "fig5_error_types", rc.dpi)


def fig_defense_forest(r: Results, out: Path) -> Path:
    """Defended − clean accuracy (pp) with 95% CIs, all 50 comparisons.

    Args:
        r: Results.
        out: Figure folder.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rc = r.cfg.report
    order = [m.experiment for m in r.cfg.models if m.experiment in set(r.defended["clean"])]
    rows = pd.concat([r.defended[r.defended["clean"] == c] for c in order])
    fig, axes = plt.subplots(1, len(METRIC_ORDER), figsize=(7.4, 3.6), sharey=True)
    ys = np.arange(len(rows))[::-1]
    for ax, metric in zip(axes, METRIC_ORDER, strict=True):
        d = r.defense[r.defense["metric"] == metric].set_index("defended").loc[rows["defended"]]
        ax.axvline(0, color=rc.neutral, linewidth=1)
        for y, (_, row) in zip(ys, d.iterrows(), strict=True):
            c = r.colors[row["clean"]]
            ax.plot(
                [100 * row["diff_lo"], 100 * row["diff_hi"]],
                [y, y],
                color=c,
                linewidth=2,
                solid_capstyle="round",
            )
            ax.scatter(
                100 * row["diff"],
                y,
                s=36,
                zorder=3,
                color=c if row["significant"] else "white",
                edgecolor=c,
                linewidth=1.5,
            )
        ax.set_title(r.attack_names[metric], fontsize=rc.font_size)
        ax.set_xlabel("Δ acc. (pp)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.grid(axis="y", visible=False)
    labels = [f"{r.names[c]} {lab}" for c, lab in zip(rows["clean"], rows["label"], strict=True)]
    axes[0].set_yticks(ys, labels)
    fig.suptitle(
        "Defended − clean accuracy (pp), 95% CI; filled = Holm-significant",
        x=0.01,
        ha="left",
        fontsize=rc.font_size,
    )
    fig.tight_layout()
    return _save(fig, out, "fig6_defense_delta", rc.dpi)


FIGURES = (
    fig_robustness_heatmap,
    fig_valid_asr,
    fig_at_ratio,
    fig_tau,
    fig_error_types,
    fig_defense_forest,
)


# --------------------------------------------------------------------------- numbers.md
def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts with dotted keys (lists kept as values).

    Args:
        d: Nested mapping.
        prefix: Key prefix.

    Returns:
        Flat mapping.
    """
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out |= _flatten(v, key + ".")
        elif v is not None:
            out[key] = v
    return out


def hp(value: Any) -> str:
    """Format a hyperparameter exactly (no rounding, no thousands separator).

    Args:
        value: Config value.

    Returns:
        ``—`` if missing, ``yes``/``no`` for booleans, else ``str(value)``.
    """
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def numbers_dataset(r: Results) -> str:
    """Dataset statistics section.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    path = r.root / "data" / "processed" / r.cfg.dataset / "manifest.json"
    m = json.loads(path.read_text("utf-8"))
    rows = [
        {
            "split": s,
            "examples": fmt(n),
            "negative": fmt(m["class_distribution"][s]["negative"]),
            "positive": fmt(m["class_distribution"][s]["positive"]),
            "positive %": fmt(m["class_distribution"][s]["positive"] / n, 1, 100),
            "source": m["sources"].get(s, {}).get("hf_path", "test subset"),
        }
        for s, n in m["sizes"].items()
    ]
    filt = md_table([{"filter": k, "count": fmt(v)} for k, v in m["filter_stats"].items()])
    sha = md_table([{"file": k, "sha256": f"`{v[:12]}…`"} for k, v in m["sha256"].items()])
    return section("1. Dataset (SST-2)", f"{md_table(rows)}\n\n{filt}\n\n{sha}", [r.rel(path)])


def numbers_hyperparameters(r: Results) -> str:
    """Hyperparameters of the clean models, attacks, defenses and statistics.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    from models.utils import config_to_dict, load_attack_config, load_config, load_defense_config

    cfgs = {
        m.experiment: _flatten(
            {
                k: v
                for k, v in config_to_dict(
                    load_config(r.root / "configs" / f"{m.experiment}.yaml")
                ).items()
                if k in ("model", "training", "data")
            }
        )
        for m in r.cfg.models
    }
    keys = sorted({k for c in cfgs.values() for k in c})
    model_rows = [{"key": k} | {r.names[e]: hp(c.get(k)) for e, c in cfgs.items()} for k in keys]
    attack = _flatten(config_to_dict(load_attack_config(r.root / "configs" / "attacks.yaml")))
    defense = _flatten(config_to_dict(load_defense_config(r.root / "configs" / "defenses.yaml")))
    seeds = {"seeds": str(r.cfg.seeds)}
    body = (
        md_table(model_rows)
        + "\n\n**Attacks**\n\n"
        + md_table([{"key": k, "value": str(v)} for k, v in attack.items()])
        + "\n\n**Defenses and statistics**\n\n"
        + md_table([{"key": k, "value": str(v)} for k, v in (defense | seeds).items()])
    )
    srcs = [f"configs/{m.experiment}.yaml" for m in r.cfg.models] + [
        "configs/base_sst2.yaml",
        "configs/attacks.yaml",
        "configs/defenses.yaml",
        "configs/analysis.yaml",
    ]
    return section("2. Hyperparameters", body, srcs)


def numbers_clean_models(r: Results) -> str:
    """Clean models: accuracy, macro-F1, size, time.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    rows = []
    for m in r.cfg.models:
        ms = r.train_metrics(m.experiment)
        acc = [x["test"]["accuracy"] for x in ms]
        f1 = [x["test"]["macro_f1"] for x in ms]
        rows.append(
            {
                "model": m.name,
                "test accuracy (%)": pm(np.mean(acc), np.std(acc, ddof=1), digits=2),
                "macro-F1 (%)": pm(np.mean(f1), np.std(f1, ddof=1), digits=2),
                "per seed acc (%)": ", ".join(fmt(a, 2, 100) for a in acc),
                "val acc at selection (%)": ", ".join(
                    fmt(x["train"]["best"]["value"], 2, 100) for x in ms
                ),
                "parameters": fmt(ms[0]["num_parameters"]),
                "checkpoint (MB)": fmt(ms[0]["checkpoint_bytes"] / 1e6, 1),
                "train time (s, mean)": fmt(np.mean([x["train"]["train_time_s"] for x in ms]), 0),
                "device": ms[0]["hardware"].get("gpu") or ms[0]["hardware"].get("cpu"),
            }
        )
    srcs = [
        f"results/{m.experiment}/{{{','.join(map(str, r.cfg.seeds))}}}/metrics.json"
        for m in r.cfg.models
    ]
    return section(
        "3. Clean models (test set, n = 1,821; mean ± std over seeds)", md_table(rows), srcs
    )


def _model_ci(r: Results) -> dict[tuple[str, str], tuple[float, float]]:
    """95% bootstrap CI of each clean model's accuracy per metric, from the capacity comparisons.

    Args:
        r: Results.

    Returns:
        ``{(model, metric): (lo, hi)}``.
    """
    cap = pd.read_csv(r.analysis / "capacity_comparisons.csv")
    out: dict[tuple[str, str], tuple[float, float]] = {}
    for row in cap.itertuples():
        out[(row.larger, row.metric)] = (row.larger_lo, row.larger_hi)
        out[(row.smaller, row.metric)] = (row.smaller_lo, row.smaller_hi)
    return out


def numbers_robustness(r: Results) -> str:
    """Robustness table (Phase 3) with raw and valid ASR.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    cis = _model_ci(r)
    rows = []
    for m in r.cfg.models:
        for a in r.cfg.attacks:
            x = r.robustness[
                (r.robustness["model"] == m.experiment) & (r.robustness["attack"] == a.key)
            ].iloc[0]
            lo, hi = cis.get((m.experiment, a.key), (None, None))
            rows.append(
                {
                    "model": m.name,
                    "attack": a.name,
                    "clean acc (%)": pm(x["clean_accuracy_mean"], x["clean_accuracy_std"]),
                    "acc under attack (%)": pm(
                        x["accuracy_under_attack_mean"], x["accuracy_under_attack_std"]
                    ),
                    "95% CI": ci(lo, hi),
                    "ASR (%)": pm(x["attack_success_rate_mean"], x["attack_success_rate_std"]),
                    "label preserved": fmt(x["label_preservation_rate"], 1, 100),
                    "valid ASR (%)": pm(
                        x["valid_attack_success_rate_mean"], x["valid_attack_success_rate_std"]
                    ),
                    "words perturbed (%)": fmt(x["avg_pct_words_perturbed_mean"]),
                    "queries": fmt(x["avg_num_queries_mean"]),
                    "similarity": fmt(x["avg_similarity_mean"], 3),
                }
            )
    body = (
        md_table(rows)
        + "\n\nClean acc here = share of the 500-example attack subset classified correctly "
        "before the attack, (n − skipped) / n; section 3 is the full test set. ASR = successful / "
        "attacked (correct before "
        "the attack). Valid ASR = ASR × label-preservation rate of the attack (section 7); "
        "back-translation has none. "
        "CI: paired bootstrap of the seed-averaged per-example outcome (10,000 resamples), from "
        "the capacity "
        "comparisons. Effort columns are means over successful attacks."
    )
    return section(
        "4. Robustness (Phase 3): clean models × attacks, 3 seeds",
        body,
        [
            "results/attacks/robustness_table.csv",
            "results/attacks/robustness_runs.csv",
            f"{r.cfg.out_dir}/capacity_comparisons.csv",
        ],
    )


def numbers_capacity(r: Results) -> str:
    """Model-capacity ablation comparisons.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    cap = pd.read_csv(r.analysis / "capacity_comparisons.csv")
    rows = [
        {
            "larger": r.names[x.larger],
            "smaller": r.names[x.smaller],
            "metric": r.attack_names[x.metric],
            "smaller acc (%)": fmt(x.smaller_acc, 1, 100),
            "larger acc (%)": fmt(x.larger_acc, 1, 100),
            "Δ pp [95% CI]": f"{fmt(x.diff, 1, 100, True)} {ci(x.diff_lo, x.diff_hi, signed=True)}",
            "p (bootstrap)": fmt(x.p_bootstrap, 4),
            "p (Holm)": fmt(x.p_holm, 3),
            "significant": fmt(x.significant),
            "McNemar k/3": x.mcnemar_consistent,
        }
        for x in cap.itertuples()
    ]
    body = md_table(rows) + f"\n\nHolm over these {len(cap)} comparisons; α = 0.05."
    return section(
        "5. Model capacity / pretraining ablation",
        body,
        [f"{r.cfg.out_dir}/capacity_comparisons.csv"],
    )


def numbers_tau(r: Results) -> str:
    """Back-translation τ curve and calibration.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    curves = r.tau_curves()
    g = curves.groupby(["model", "tau"])
    agg = g[["attack_success_rate", "accuracy_under_attack"]].agg(["mean", "std"]).reset_index()
    rows = [
        {
            "model": r.names[x[("model", "")]],
            "τ": fmt(x[("tau", "")], 2),
            "ASR (%)": pm(x[("attack_success_rate", "mean")], x[("attack_success_rate", "std")]),
            "acc under attack (%)": pm(
                x[("accuracy_under_attack", "mean")], x[("accuracy_under_attack", "std")]
            ),
        }
        for _, x in agg.iterrows()
    ]
    order = {m.experiment: i for i, m in enumerate(r.cfg.models)}
    rows.sort(key=lambda d: (order[next(k for k, v in r.names.items() if v == d["model"])], d["τ"]))
    cal = pd.read_csv(r.labels / "tau_calibration.csv")
    cal_rows = [
        {
            "bin lower edge": fmt(x.calibration_bin, 2),
            "n": x.n,
            "preserved": x.n_preserved,
            "rate (%)": fmt(x.preservation, 0, 100),
            "passes (≥ 90%)": fmt(bool(x.passes)),
        }
        for x in cal.itertuples()
    ]
    summary = json.loads((r.labels / "summary.json").read_text("utf-8"))
    body = (
        md_table(rows)
        + "\n\n**Calibration (manual labels)**\n\n"
        + md_table(cal_rows)
        + f"\n\nSelected τ = {summary['tau_selected']} (config: {summary['tau_in_config']})."
    )
    return section(
        "6. Back-translation: τ curve and calibration",
        body,
        [
            "results/attacks/<model>/backtranslation/<seed>/metrics.json (`metrics.tau_curve`)",
            r.rel(r.labels / "tau_calibration.csv"),
            r.rel(r.labels / "summary.json"),
        ],
    )


def numbers_labels(r: Results) -> str:
    """Manual labels: label preservation and error types.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    from models.utils import load_defense_config
    from src.evaluation import wilson_interval

    pres = pd.read_csv(r.labels / "preservation_by_model_attack.csv")
    level = load_defense_config(r.root / "configs" / "defenses.yaml").statistics.ci_level
    rows = []
    for x in pres.itertuples():
        lo, hi = wilson_interval(int(x.n_yes), int(x.n), level)
        rows.append(
            {
                "model": r.names.get(x.model, x.model),
                "attack": r.attack_names.get(x.attack, x.attack),
                "n": x.n,
                "yes": x.n_yes,
                "no": x.n_no,
                "unsure": x.n_unsure,
                "preserved (%)": fmt(x.label_preserved_rate, 1, 100),
                f"Wilson {100 * level:.0f}% CI": ci(lo, hi),
            }
        )
    counts = pd.read_csv(r.labels / "error_type_counts.csv")
    piv = counts.pivot(index="error_type", columns="attack", values="n_main").fillna(0).astype(int)
    et_rows = [
        {"error type (main)": t} | {r.attack_names[a]: int(piv.loc[t, a]) for a in piv.columns}
        for t in piv.index
    ]
    summary = json.loads((r.labels / "summary.json").read_text("utf-8"))
    body = (
        md_table(rows)
        + "\n\n**Main error type (counts)**\n\n"
        + md_table(et_rows)
        + f"\n\nOverall label preserved over the {summary['n_attack_rows']} labelled "
        f"successful attacks: {fmt(summary['attack_label_preserved_rate'], 0, 100)}%. "
        "'unsure' counts as not preserved. Wilson score intervals (`src.evaluation."
        "wilson_interval`) at the `statistics.ci_level` of `configs/defenses.yaml`. "
        "Back-translation column = calibration candidates, not successful attacks."
    )
    return section(
        "7. Manual labels: label preservation and error types (seed 42)",
        body,
        [
            r.rel(r.labels / "preservation_by_model_attack.csv"),
            r.rel(r.labels / "error_type_counts.csv"),
            r.rel(r.labels / "summary.json"),
        ],
    )


def numbers_defenses(r: Results) -> str:
    """All defended-vs-clean comparisons.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    lab = r.defended.set_index("defended")["label"]
    order = [m.experiment for m in r.cfg.models]
    d = r.defense.copy()
    d["_m"] = d["clean"].map({e: i for i, e in enumerate(order)})
    d["_d"] = d["defended"].map({e: i for i, e in enumerate(r.defended["defended"])})
    d["_k"] = d["metric"].map({e: i for i, e in enumerate(METRIC_ORDER)})
    rows = []

    def pct(v: Any) -> str:
        return fmt(v, 1, 100)

    for x in d.sort_values(["_m", "_d", "_k"]).itertuples():
        delta = f"{fmt(x.diff, 1, 100, True)} {ci(x.diff_lo, x.diff_hi, signed=True)}"
        rows.append(
            {
                "model": r.names[x.clean],
                "defense": lab[x.defended],
                "metric": r.attack_names[x.metric],
                "clean acc (%) [CI]": f"{pct(x.clean_acc)} {ci(x.clean_lo, x.clean_hi)}",
                "defended acc (%) [CI]": f"{pct(x.defended_acc)} "
                f"{ci(x.defended_lo, x.defended_hi)}",
                "seed std (clean / def.)": f"{pct(x.clean_seed_std)} / {pct(x.defended_seed_std)}",
                "Δ pp [95% CI]": delta,
                "p (bootstrap)": fmt(x.p_bootstrap, 4),
                "p (Holm)": fmt(x.p_holm, 3),
                "sig.": "*" if x.significant else "",
                "McNemar k/3": x.mcnemar_consistent,
                "ASR (%) clean → def.": f"{pct(x.clean_asr)} → {pct(x.defended_asr)}",
                "valid ASR (%) clean → def.": f"{pct(x.clean_valid_asr)} → "
                f"{pct(x.defended_valid_asr)}",
            }
        )
    n_sig = int(r.defense["significant"].sum())
    body = (
        md_table(rows) + f"\n\n{len(r.defense)} comparisons, {n_sig} Holm-significant (α = 0.05). "
        "Clean rows: full test set (1,821); attack rows: 500-example subset. "
        "Smallest attainable bootstrap p = 2/10,001."
    )
    return section(
        "8. Defenses vs clean (Phase 4)",
        body,
        [f"results/defenses/{r.cfg.dataset}/comparisons.csv"],
    )


def numbers_at_generation(r: Results) -> str:
    """AT pool generation statistics and expected label noise.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    base = r.root / "data" / "processed" / r.cfg.dataset / "defenses" / "adversarial"
    rows, srcs = [], []
    for path in sorted(base.glob("*/*/manifest.json")):
        man = json.loads(path.read_text("utf-8"))
        srcs.append(r.rel(path))
        for recipe, s in man.get("per_recipe", {}).items():
            rows.append(
                {
                    "clean model": r.names.get(path.parent.parent.name, path.parent.parent.name),
                    "seed": path.parent.name,
                    "recipe": recipe,
                    "attacked": fmt(s.get("attempted")),
                    "successful": fmt(s.get("successful")),
                    "ASR on source phrases (%)": fmt(s.get("attack_success_rate"), 1, 100),
                }
            )
    noise = pd.read_csv(r.analysis / "at_label_noise.csv")
    tot = noise.groupby(["clean", "seed"])[["n", "expected_mislabelled"]].sum().reset_index()
    nrows = [
        {
            "clean model": r.names[x.clean],
            "seed": x.seed,
            "AT examples": fmt(int(x.n)),
            "expected mislabelled": fmt(x.expected_mislabelled, 0),
            "share (%)": fmt(x.expected_mislabelled / x.n, 1, 100),
        }
        for x in tot.itertuples()
    ]
    body = (
        md_table(rows)
        + "\n\n**Expected label noise (TextFooler half × (1 − 20/34))**\n\n"
        + md_table(nrows)
    )
    return section(
        "9. Adversarial-training data",
        body,
        [
            "data/processed/sst2/defenses/adversarial/<model>/<seed>/manifest.json",
            f"{r.cfg.out_dir}/at_label_noise.csv",
        ],
    )


def numbers_phase5(r: Results) -> str:
    """Defenses error analysis and the two BiLSTM hypotheses.

    Args:
        r: Results.

    Returns:
        Markdown section.
    """
    a = r.cfg.out_dir
    v = pd.read_csv(r.analysis / "vocab_hypothesis.csv")
    v = v[~v["scope"].astype(str).str.startswith("skipped")]
    vrows = [
        {
            "model": x.model,
            "attack": r.attack_names.get(x.attack, x.attack),
            "tokenizer": x.tokenizer,
            "scope": x.scope,
            "words": fmt(x.n_words),
            "vocab size": fmt(int(x.vocab_size)) if not pd.isna(x.vocab_size) else "—",
            "orig <unk> (%)": fmt(x.orig_unk_rate, 1, 100),
            "perturbed <unk> (%)": fmt(x.pert_unk_rate, 1, 100),
            "subwords orig → pert.": f"{fmt(x.orig_subwords_mean, 2)} → "
            f"{fmt(x.pert_subwords_mean, 2)}",
            "pert. single piece (%)": fmt(x.pert_single_piece_rate, 1, 100),
        }
        for x in v.itertuples()
    ]
    c = pd.read_csv(r.analysis / "capacity_hypothesis.csv")
    crows = [
        {
            "model": r.names[x.clean],
            "defense": x.label,
            "parameters": fmt(int(x.num_parameters)),
            "clean acc cost pp [95% CI]": f"{fmt(x.cost_pp, 2, signed=True)} "
            f"{ci(x.cost_lo_pp, x.cost_hi_pp, 1.0, True)}",
            "p (Holm)": fmt(x.p_holm, 3),
            "sig.": "*" if x.significant else "",
            "train loss at selection clean → def.": f"{fmt(x.train_loss_clean, 3)} → "
            f"{fmt(x.train_loss_defended, 3)}",
            "ratio": fmt(x.train_loss_ratio, 2),
        }
        for x in c.itertuples()
    ]
    t = pd.read_csv(r.analysis / "transitions.csv")
    trows = [
        {
            "defended": f"{r.names[x.clean]} {x.label}",
            "metric": r.attack_names[x.metric],
            "both right": x.both_right,
            "fixed": x.fixed,
            "broken": x.broken,
            "both wrong": x.both_wrong,
            "net": f"{x.net:+d}",
            "churn (%)": fmt(x.churn, 1, 100),
        }
        for x in t.itertuples()
    ]
    e = pd.read_csv(r.analysis / "effort.csv")

    def arrow(row: Any, metric: str, digits: int = 1) -> str:
        """``clean → defended`` for one effort metric."""
        clean, defended = getattr(row, f"clean_{metric}"), getattr(row, f"defended_{metric}")
        return f"{fmt(clean, digits)} → {fmt(defended, digits)}"

    erows = [
        {
            "defended": x.defended,
            "attack": r.attack_names[x.attack],
            "words perturbed (%) clean → def.": arrow(x, "avg_pct_words_perturbed"),
            "queries clean → def.": arrow(x, "avg_num_queries"),
            "similarity clean → def.": arrow(x, "avg_similarity", 3),
        }
        for x in e.itertuples()
    ]
    tr = pd.read_csv(r.analysis / "transfer.csv")
    ok = tr[~tr["skipped"].astype(bool)].copy()
    ok.loc[ok["target_kind"] == "control", "label"] = "control"  # pool the control over its seeds
    pooled = ok.groupby(["clean", "target_kind", "label", "attack"], sort=False)[
        ["n", "n_original_right", "n_fooled"]
    ].sum()
    pooled = pooled.reset_index()
    pooled["control"] = pooled["target_kind"] == "control"
    xrows = [
        {
            "examples from": r.names[x.clean],
            "replayed on": "clean, other seed (control)" if x.control else x.label,
            "attack": r.attack_names[x.attack],
            "adv. examples": fmt(int(x.n)),
            "target right on original": fmt(int(x.n_original_right)),
            "fooled": fmt(int(x.n_fooled)),
            "fooled (%)": fmt(x.n_fooled / x.n_original_right, 1, 100),
        }
        for x in pooled.itertuples()
    ]
    skipped = tr[tr["skipped"].astype(bool)][["target", "target_seed"]].drop_duplicates()
    skip_txt = ", ".join(f"{x.target}/{x.target_seed}" for x in skipped.itertuples()) or "none"
    body = (
        "**Hypothesis 1: perturbed words vs tokenizer (seed 42)**\n\n"
        + md_table(vrows)
        + "\n\n**Hypothesis 2: AT clean-accuracy cost vs size (3 seeds)**\n\n"
        + md_table(crows)
        + "\n\n**Outcome transitions vs clean model (examples × 3 seeds)**\n\n"
        + md_table(trows)
        + "\n\n**Successful-attack effort (seed means)**\n\n"
        + md_table(erows)
        + "\n\n**Transfer: clean model's successful adversarial examples replayed (pooled over "
        "seeds)**\n\n" + md_table(xrows) + f"\n\nSkipped (checkpoint not local): {skip_txt}."
    )
    return section(
        "10. Phase 5: defenses error analysis and BiLSTM hypotheses",
        body,
        [
            f"{a}/vocab_hypothesis.csv",
            f"{a}/capacity_hypothesis.csv",
            f"{a}/transitions.csv",
            f"{a}/effort.csv",
            f"{a}/transfer.csv",
            f"{a}/README.md (verdicts)",
        ],
    )


NUMBERS = (
    numbers_dataset,
    numbers_hyperparameters,
    numbers_clean_models,
    numbers_robustness,
    numbers_capacity,
    numbers_tau,
    numbers_labels,
    numbers_defenses,
    numbers_at_generation,
    numbers_phase5,
)


def write_numbers(r: Results, path: Path, figures: Sequence[Path]) -> Path:
    """Write ``numbers.md``: every final number with its source file, no prose.

    Args:
        r: Results.
        path: Output path.
        figures: Figure files (listed at the end with their sources).

    Returns:
        The written path.
    """
    head = (
        "# TextShield — final numbers for the report\n\n"
        "Generated by `python -m src.report` from results files "
        "(do not edit by hand; re-run to refresh). "
        f"Dataset: {r.cfg.dataset}. Seeds: {r.cfg.seeds}. "
        "Percentages unless stated; ± = std over seeds; "
        "CIs are 95% paired-bootstrap percentile intervals.\n"
    )
    fig_rows = [
        {"figure": f"`{r.rel(f)}`", "data": src}
        for f, src in zip(
            figures,
            (
                "results/attacks/robustness_table.csv",
                "results/attacks/robustness_table.csv",
                f"results/defenses/{r.cfg.dataset}/comparisons.csv",
                "results/attacks/<model>/backtranslation/<seed>/metrics.json; tau_calibration.csv",
                "results/labelling/sst2_seed42/error_analysis/error_type_counts.csv",
                f"results/defenses/{r.cfg.dataset}/comparisons.csv",
            ),
            strict=True,
        )
    ]
    parts = [head, *(fn(r) for fn in NUMBERS), "## 11. Figures\n\n" + md_table(fig_rows) + "\n"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    import argparse

    from models.utils import REPO_ROOT, load_analysis_config, set_seed

    parser = argparse.ArgumentParser(
        description="Report figures and numbers.md from results files."
    )
    parser.add_argument("--config", default="configs/analysis.yaml")
    args = parser.parse_args(argv)
    cfg = load_analysis_config(REPO_ROOT / args.config)
    set_seed(cfg.seeds[0])
    r = Results(cfg, REPO_ROOT)
    _style(cfg.report)
    figs = [fn(r, REPO_ROOT / cfg.report.figures_dir) for fn in FIGURES]
    for f in figs:
        print(f"figure -> {f}")
    print(f"numbers -> {write_numbers(r, REPO_ROOT / cfg.report.numbers_path, figs)}")


if __name__ == "__main__":
    main()
