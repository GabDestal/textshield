"""Phase 5 analysis of finished runs: defenses error analysis, BiLSTM hypotheses, capacity.

Everything here reads ``results/`` (and, for two analyses, local checkpoints) and writes
**derived** files to ``results/analysis/<dataset>/``, rebuilt on every call:

- ``capacity_comparisons.csv``: model-capacity ablation. Larger vs smaller clean model, same
  statistics as the defense report (paired bootstrap on seed-averaged correctness, Holm over
  this family, per-seed McNemar).
- ``transitions.csv``: per defended model x metric, how the per-example outcome changes from
  the clean model (same seed): *fixed* (clean wrong, defended right), *broken* (the reverse),
  both right, both wrong. A net gain is fixed - broken; the churn shows how much of the
  model's behaviour a defense reshuffles.
- ``effort.csv``: what a successful attack needs, clean vs defended: % words perturbed,
  queries, similarity (seed means from the robustness table).
- ``transfer.csv``: the clean model's successful adversarial examples (Phase 3, same seed)
  replayed on the defended model, with a clean model of another seed as the control. Static
  AT is trained against the clean model, so this shows whether it closes those holes; the
  adaptive re-attack (Phase 4) shows whether new ones open.
- ``at_label_noise.csv``: expected share of mislabelled AT examples, from the per-attack
  label-preservation rates of the manual labels.
- ``vocab_hypothesis.csv``, ``capacity_hypothesis.csv``: the two BiLSTM hypotheses.

Usage: ``python -m src.analysis [--config configs/analysis.yaml]``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.utils import AnalysisConfig, load_config, set_seed
from src.evaluation import (
    FAILED,
    attack_correctness,
    clean_correctness,
    defense_report,
    label_preservation_by_attack,
)

SUCCESSFUL = "successful"
CLEAN_METRIC = "clean"
DEFENSE_SHORT = {"adversarial": "AT", "eda": "EDA", "backtranslation": "BT"}
EFFORT_METRICS = ("avg_pct_words_perturbed", "avg_num_queries", "avg_similarity")


# --------------------------------------------------------------------------- defended models
def defended_experiments(config_dir: Path) -> pd.DataFrame:
    """Every defended experiment config (a YAML with a ``defense:`` section).

    Args:
        config_dir: ``configs``.

    Returns:
        Columns ``defended``, ``clean``, ``defense_type``, ``ratio``, ``label`` (e.g.
        ``AT-2.5``), ``seeds`` (list), sorted by clean model, type and ratio.
    """
    rows = []
    for p in sorted(config_dir.glob("*.yaml")):
        if not re.search(r"^defense:", p.read_text("utf-8"), re.M):
            continue
        cfg = load_config(p)
        d = cfg.defense
        if d is None:
            continue
        pct = f"{100 * d.ratio:g}"
        rows.append(
            {
                "defended": cfg.experiment_name,
                "clean": d.base_experiment,
                "defense_type": d.type,
                "ratio": d.ratio,
                "label": f"{DEFENSE_SHORT[d.type]}-{pct}",
                "seeds": list(cfg.seeds),
            }
        )
    order = {t: i for i, t in enumerate(DEFENSE_SHORT)}
    df = pd.DataFrame(rows)
    df["_t"] = df["defense_type"].map(order)
    return df.sort_values(["clean", "_t", "ratio"]).drop(columns="_t").reset_index(drop=True)


def make_loader(
    results_root: Path, attack_root: Path
) -> Callable[[str, str, Sequence[int]], np.ndarray]:
    """Correctness loader for :func:`src.evaluation.defense_report`.

    Args:
        results_root: ``results``.
        attack_root: ``results/attacks``.

    Returns:
        ``(experiment, metric, seeds) -> [n_seeds, n]`` booleans; metric ``clean`` reads the
        test predictions, any other metric the attack run of that name.
    """

    def load(exp: str, metric: str, seeds: Sequence[int]) -> np.ndarray:
        if metric == CLEAN_METRIC:
            return clean_correctness(results_root, exp, seeds)
        return attack_correctness(attack_root, exp, metric, seeds)

    return load


# --------------------------------------------------------------------------- capacity ablation
def capacity_comparisons(
    pairs: Sequence[Sequence[str]],
    seeds: Sequence[int],
    attacks: Sequence[str],
    load: Callable[[str, str, Sequence[int]], np.ndarray],
    stats: Any,
) -> pd.DataFrame:
    """Larger vs smaller clean model, with the defense report's statistics.

    Args:
        pairs: ``[larger, smaller]`` experiment pairs.
        seeds: Seeds (same-index seeds are paired for McNemar).
        attacks: Attacks compared besides clean accuracy.
        load: Correctness loader (:func:`make_loader`).
        stats: ``StatisticsConfig`` (bootstrap, alpha, McNemar threshold).

    Returns:
        :func:`defense_report` rows with ``larger``/``smaller`` instead of
        ``defended``/``clean`` (``smaller_acc`` is the reference, ``diff`` = larger - smaller).
    """
    table, missing = defense_report(
        [(big, small, seeds) for big, small in pairs],
        attacks,
        load,
        stats.n_bootstrap,
        stats.ci_level,
        stats.alpha,
        stats.seed,
        stats.mcnemar_exact_below,
    )
    if missing:
        raise FileNotFoundError(f"capacity ablation: missing runs {missing}")
    rename = {"defended": "larger", "clean": "smaller"}
    rename |= {c: c.replace("defended_", "larger_") for c in table if c.startswith("defended_")}
    rename |= {c: c.replace("clean_", "smaller_") for c in table if c.startswith("clean_")}
    return table.rename(columns=rename)


# --------------------------------------------------------------------------- transitions
def outcome_transitions(ref: np.ndarray, cmp: np.ndarray) -> dict[str, int]:
    """Per-example outcome changes from a reference to a compared model, summed over seeds.

    Args:
        ref: ``[n_seeds, n]`` reference correctness (clean model).
        cmp: ``[n_seeds, n]`` compared correctness (defended model, same seeds in order).

    Returns:
        ``both_right``, ``fixed`` (ref wrong, cmp right), ``broken`` (ref right, cmp wrong),
        ``both_wrong``, ``n`` (examples x seeds).

    Raises:
        ValueError: On shape mismatch.
    """
    ref, cmp = np.asarray(ref, dtype=bool), np.asarray(cmp, dtype=bool)
    if ref.shape != cmp.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {cmp.shape}")
    return {
        "both_right": int((ref & cmp).sum()),
        "fixed": int((~ref & cmp).sum()),
        "broken": int((ref & ~cmp).sum()),
        "both_wrong": int((~ref & ~cmp).sum()),
        "n": int(ref.size),
    }


def transitions_table(
    defended: pd.DataFrame,
    metrics: Sequence[str],
    load: Callable[[str, str, Sequence[int]], np.ndarray],
) -> pd.DataFrame:
    """Outcome transitions for every defended model and metric.

    Args:
        defended: :func:`defended_experiments` output.
        metrics: ``clean`` and the attacks.
        load: Correctness loader.

    Returns:
        One row per (defended, metric) with the counts, ``net`` = fixed - broken and
        ``churn`` = (fixed + broken) / n.
    """
    rows = []
    for d in defended.itertuples():
        for metric in metrics:
            t = outcome_transitions(
                load(d.clean, metric, d.seeds), load(d.defended, metric, d.seeds)
            )
            rows.append(
                {"defended": d.defended, "clean": d.clean, "label": d.label, "metric": metric}
                | t
                | {"net": t["fixed"] - t["broken"], "churn": (t["fixed"] + t["broken"]) / t["n"]}
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- attack effort
def effort_table(defended: pd.DataFrame, robustness: pd.DataFrame) -> pd.DataFrame:
    """Successful-attack effort, clean vs defended model (seed means).

    Args:
        defended: :func:`defended_experiments` output.
        robustness: ``results/attacks/robustness_table.csv``.

    Returns:
        One row per (defended, attack): ``clean_<m>``, ``defended_<m>`` and ``delta_<m>`` for
        each effort metric (``avg_pct_words_perturbed``, ``avg_num_queries``,
        ``avg_similarity``; means over successful attacks).
    """
    rob = robustness.set_index(["model", "attack"])
    rows = []
    for d in defended.itertuples():
        for attack in sorted(set(robustness["attack"])):
            if (d.defended, attack) not in rob.index or (d.clean, attack) not in rob.index:
                continue
            row: dict[str, Any] = {"defended": d.defended, "label": d.label, "attack": attack}
            for m in EFFORT_METRICS:
                c, x = (
                    rob.loc[(d.clean, attack), f"{m}_mean"],
                    rob.loc[(d.defended, attack), f"{m}_mean"],
                )
                row |= {f"clean_{m}": c, f"defended_{m}": x, f"delta_{m}": x - c}
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- transfer
def successful_examples(attack_root: Path, experiment: str, attack: str, seed: int) -> pd.DataFrame:
    """Successful attacks of one run.

    Args:
        attack_root: ``results/attacks``.
        experiment: Attacked model.
        attack: Attack name.
        seed: Seed.

    Returns:
        Rows of ``examples.csv`` with ``result == successful``.
    """
    df = pd.read_csv(attack_root / experiment / attack / str(seed) / "examples.csv")
    return df[df["result"] == SUCCESSFUL].reset_index(drop=True)


def fooled_rate(
    predict: Callable[[list[str]], np.ndarray], examples: pd.DataFrame
) -> dict[str, Any]:
    """How often a model is fooled by adversarial texts found against another model.

    Args:
        predict: ``texts -> predicted label ids``.
        examples: Successful attacks (``original_text``, ``perturbed_text``, ``label``).

    Returns:
        ``n``, ``n_original_right`` (the model is right on the original text), ``n_fooled``
        (right on the original, wrong on the adversarial text) and ``fooled_rate`` =
        n_fooled / n_original_right (``None`` if 0): an ASR conditioned like the attack's.
    """
    if len(examples) == 0:
        return {"n": 0, "n_original_right": 0, "n_fooled": 0, "fooled_rate": None}
    gold = examples["label"].to_numpy()
    right = predict(examples["original_text"].tolist()) == gold
    fooled = right & (predict(examples["perturbed_text"].tolist()) != gold)
    n_right = int(right.sum())
    return {
        "n": len(examples),
        "n_original_right": n_right,
        "n_fooled": int(fooled.sum()),
        "fooled_rate": float(fooled.sum() / n_right) if n_right else None,
    }


def transfer_table(
    defended: pd.DataFrame,
    attacks: Sequence[str],
    attack_root: Path,
    checkpoint_root: Path,
    device: str,
    batch_size: int,
) -> pd.DataFrame:
    """Replay each clean model's successful attacks on its defended models and a control.

    For seed ``s``, the examples are those that fooled the clean model of seed ``s``. Targets:
    every defended model of that seed with a local checkpoint, and the clean model of the next
    seed (cyclic) as the control. Models without a local checkpoint get a ``skipped`` row.

    Args:
        defended: :func:`defended_experiments` output.
        attacks: Attacks replayed.
        attack_root: ``results/attacks``.
        checkpoint_root: ``checkpoints``.
        device: Inference device.
        batch_size: Inference batch size.

    Returns:
        One row per (clean, seed, target, attack): ``target_kind`` (``defended`` or
        ``control``), ``label`` and the :func:`fooled_rate` fields, or ``skipped``.
    """
    from src.inference import load_classifier

    cache: dict[Path, Any] = {}

    def predictor(directory: Path) -> Callable[[list[str]], np.ndarray] | None:
        if not (directory / "meta.json").exists():
            return None
        if directory not in cache:
            cache[directory] = load_classifier(directory, device, batch_size)
        return cache[directory].predict

    rows = []
    for clean, group in defended.groupby("clean", sort=False):
        seeds = group["seeds"].iloc[0]
        for i, s in enumerate(seeds):
            control_seed = seeds[(i + 1) % len(seeds)]
            targets = [(clean, control_seed, "control", f"clean seed {control_seed}")]
            targets += [
                (d, s, "defended", lab)
                for d, lab in zip(group["defended"], group["label"], strict=True)
            ]
            for target, t_seed, kind, label in targets:
                pred = predictor(checkpoint_root / target / str(t_seed))
                for attack in attacks:
                    base = {
                        "clean": clean,
                        "seed": s,
                        "target": target,
                        "target_seed": t_seed,
                        "target_kind": kind,
                        "label": label,
                        "attack": attack,
                    }
                    if pred is None:
                        rows.append(base | {"skipped": True})
                        continue
                    ex = successful_examples(attack_root, clean, attack, s)
                    rows.append(base | {"skipped": False} | fooled_rate(pred, ex))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- AT label noise
def at_label_noise(
    defense_data: Path, defended: pd.DataFrame, preservation: dict[str, float]
) -> pd.DataFrame:
    """Expected mislabelled AT examples: per recipe, count x (1 - label-preservation rate).

    Args:
        defense_data: ``data/processed/<dataset>/defenses``.
        defended: :func:`defended_experiments` output (only the clean models are used).
        preservation: ``{attack: label-preservation rate}`` from the manual labels.

    Returns:
        One row per (clean model, seed, recipe) of the full AT pool: ``n``, ``preservation``,
        ``expected_mislabelled``.
    """
    rows = []
    for clean in defended["clean"].unique():
        for path in sorted((defense_data / "adversarial" / clean).glob("*/adversarial.csv")):
            df = pd.read_csv(path)
            for recipe, n in df["recipe"].value_counts().sort_index().items():
                rate = preservation.get(str(recipe))
                rows.append(
                    {
                        "clean": clean,
                        "seed": int(path.parent.name),
                        "recipe": recipe,
                        "n": int(n),
                        "preservation": rate,
                        "expected_mislabelled": None if rate is None else n * (1 - rate),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- hypothesis 1
def parse_words_changed(cell: Any) -> list[tuple[str, str]]:
    """Parse TextAttack-style ``"a -> b; c -> d"`` into word pairs.

    Args:
        cell: ``words_changed`` value (NaN or empty for no change).

    Returns:
        ``[(original, perturbed), ...]``.
    """
    if not isinstance(cell, str) or not cell.strip():
        return []
    pairs = []
    for part in cell.split("; "):
        if " -> " in part:
            a, b = part.split(" -> ", 1)
            pairs.append((a.strip(), b.strip()))
    return pairs


def unk_stats(pairs: Sequence[tuple[str, str]], vocab: Any) -> dict[str, Any]:
    """How a word vocabulary sees perturbed words.

    A word counts as ``<unk>`` if any of its tokens (``simple_tokenize``) is out of vocabulary.

    Args:
        pairs: ``(original, perturbed)`` word pairs.
        vocab: :class:`models.baseline.Vocab`.

    Returns:
        ``n_words``, ``orig_unk_rate``, ``pert_unk_rate`` and ``pert_unk_given_orig_known``
        (the edit turned a known word into ``<unk>``).
    """
    from models.baseline import simple_tokenize

    def is_unk(word: str) -> bool:
        toks = simple_tokenize(word, vocab.lowercase)
        return not toks or any(t not in vocab.stoi for t in toks)

    if not pairs:
        return {
            "n_words": 0,
            "orig_unk_rate": None,
            "pert_unk_rate": None,
            "pert_unk_given_orig_known": None,
        }
    o = np.array([is_unk(a) for a, _ in pairs])
    p = np.array([is_unk(b) for _, b in pairs])
    known = ~o
    return {
        "n_words": len(pairs),
        "orig_unk_rate": float(o.mean()),
        "pert_unk_rate": float(p.mean()),
        "pert_unk_given_orig_known": float(p[known].mean()) if known.any() else None,
    }


def subword_stats(
    pairs: Sequence[tuple[str, str]], tokenize: Callable[[str], list[str]]
) -> dict[str, Any]:
    """How a subword tokenizer sees perturbed words.

    Args:
        pairs: ``(original, perturbed)`` word pairs.
        tokenize: ``word -> subword tokens`` (e.g. a WordPiece tokenizer's ``tokenize``).

    Returns:
        ``n_words``, ``orig_subwords_mean``, ``pert_subwords_mean``, ``pert_unk_rate`` (a
        ``[UNK]`` among the pieces) and ``pert_single_piece_rate`` (the edited word is still one
        whole-word token, e.g. a typo that lands on another real word).
    """
    if not pairs:
        return {
            "n_words": 0,
            "orig_subwords_mean": None,
            "pert_subwords_mean": None,
            "pert_unk_rate": None,
            "pert_single_piece_rate": None,
        }
    o = [tokenize(a) for a, _ in pairs]
    p = [tokenize(b) for _, b in pairs]
    return {
        "n_words": len(pairs),
        "orig_subwords_mean": float(np.mean([len(t) for t in o])),
        "pert_subwords_mean": float(np.mean([len(t) for t in p])),
        "pert_unk_rate": float(np.mean([any(x == "[UNK]" for x in t) for t in p])),
        "pert_single_piece_rate": float(np.mean([len(t) == 1 for t in p])),
    }


def vocab_hypothesis(
    cfg: AnalysisConfig, attack_root: Path, checkpoint_root: Path, defense_data: Path
) -> pd.DataFrame:
    """BiLSTM hypothesis 1: unknown-token rate of perturbed words, vs WordPiece subwords.

    For each model and attack, the perturbed words of the model's own attack runs (seed
    ``vocab_hypothesis.seed``) are looked up in that model's own tokenizer, over successful
    attacks and over all attacked examples (a failed attack's last attempt included). For each
    BiLSTM and each attack in the adversarial-training pool, one more row: the pool's
    perturbed words (that seed) against its vocabulary, i.e. whether AT data could put them
    into the vocabulary at all. DeepWordBug is the hypothesis; the word-level attacks are the
    contrast (their substitutes are real words).

    Args:
        cfg: Analysis config.
        attack_root: ``results/attacks``.
        checkpoint_root: ``checkpoints``.
        defense_data: ``data/processed/<dataset>/defenses``.

    Returns:
        One row per (model, scope) with ``vocab_size`` (BiLSTM) and the
        :func:`unk_stats` / :func:`subword_stats` fields.
    """
    from transformers import AutoTokenizer

    from models.baseline import Vocab

    h = cfg.vocab_hypothesis
    rows = []

    def attack_pairs(exp: str, attack: str) -> dict[str, list[tuple[str, str]]]:
        df = pd.read_csv(attack_root / exp / attack / str(h.seed) / "examples.csv")
        attacked = df[df["result"] != "skipped"]
        ok = attacked["result"] == SUCCESSFUL
        return {
            "successful attacks": [
                p for c in attacked.loc[ok, "words_changed"] for p in parse_words_changed(c)
            ],
            "all attacked examples": [
                p for c in attacked["words_changed"] for p in parse_words_changed(c)
            ],
        }

    # The AT pool was generated against the clean BiLSTM (the first entry of the list).
    pool_path = defense_data / "adversarial" / h.bilstm[0] / str(h.seed) / "adversarial.csv"
    pool = pd.read_csv(pool_path) if pool_path.exists() else None
    for exp in h.bilstm:
        vocab = Vocab.load(checkpoint_root / exp / str(h.seed) / "vocab.json")
        for attack in h.attacks:
            scopes = attack_pairs(exp, attack)
            if pool is not None and attack in set(pool["recipe"]):
                at = pool[pool["recipe"] == attack]
                scopes["AT pool (training data)"] = [
                    (a, b)
                    for o, t in zip(at["original_text"], at["text"], strict=True)
                    for a, b in zip(o.split(), t.split(), strict=False)
                    if a != b
                ]
            for scope, pairs in scopes.items():
                rows.append(
                    {
                        "model": exp,
                        "attack": attack,
                        "tokenizer": "word vocabulary",
                        "scope": scope,
                        "vocab_size": len(vocab),
                    }
                    | unk_stats(pairs, vocab)
                )
    for exp in h.transformer:
        directory = checkpoint_root / exp / str(h.seed)
        if not (directory / "tokenizer_config.json").exists():
            rows.append(
                {"model": exp, "tokenizer": "WordPiece", "scope": "skipped: no local checkpoint"}
            )
            continue
        tok = AutoTokenizer.from_pretrained(directory)
        for attack in h.attacks:
            for scope, pairs in attack_pairs(exp, attack).items():
                rows.append(
                    {"model": exp, "attack": attack, "tokenizer": "WordPiece", "scope": scope}
                    | subword_stats(pairs, tok.tokenize)
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- hypothesis 2
def selected_train_loss(metrics: dict[str, Any]) -> float | None:
    """Training loss logged at the selected (best-validation) checkpoint.

    Args:
        metrics: A training run's ``metrics.json``.

    Returns:
        ``train_loss`` of the history entry at ``train.best.step`` (``None`` if absent, e.g.
        TF-IDF + LR has no loss history).
    """
    tr = metrics.get("train", {})
    step = (tr.get("best") or {}).get("step")
    for h in tr.get("history", []):
        if h.get("step") == step and "train_loss" in h:
            return float(h["train_loss"])
    return None


def capacity_hypothesis(
    defended: pd.DataFrame, comparisons: pd.DataFrame, results_root: Path
) -> pd.DataFrame:
    """BiLSTM hypothesis 2: clean-accuracy cost of AT vs model size, from existing results.

    Args:
        defended: :func:`defended_experiments` output.
        comparisons: ``results/defenses/<dataset>/comparisons.csv``.
        results_root: ``results``.

    Returns:
        One row per adversarial-training model: ``num_parameters``, ``ratio``, clean-accuracy
        ``cost_pp`` (defended - clean) with its CI, Holm p and significance, and the mean
        training loss at the selected checkpoint (clean and defended; the defended loss is over
        clean + adversarial training data, so only its change relative to the clean model is
        compared across architectures).
    """
    rows = []
    at = defended[defended["defense_type"] == "adversarial"]
    for d in at.itertuples():
        c = comparisons[
            (comparisons["defended"] == d.defended) & (comparisons["metric"] == CLEAN_METRIC)
        ].iloc[0]
        mets = {
            e: [
                json.loads((results_root / e / str(s) / "metrics.json").read_text("utf-8"))
                for s in d.seeds
            ]
            for e in (d.clean, d.defended)
        }
        losses = {e: [selected_train_loss(m) for m in ms] for e, ms in mets.items()}
        mean = {
            e: float(np.mean(v)) if all(x is not None for x in v) else None
            for e, v in losses.items()
        }
        rows.append(
            {
                "clean": d.clean,
                "defended": d.defended,
                "label": d.label,
                "ratio": d.ratio,
                "num_parameters": int(mets[d.clean][0]["num_parameters"]),
                "clean_acc": c["clean_acc"],
                "defended_acc": c["defended_acc"],
                "cost_pp": 100 * c["diff"],
                "cost_lo_pp": 100 * c["diff_lo"],
                "cost_hi_pp": 100 * c["diff_hi"],
                "p_holm": c["p_holm"],
                "significant": bool(c["significant"]),
                "train_loss_clean": mean[d.clean],
                "train_loss_defended": mean[d.defended],
                "train_loss_ratio": (mean[d.defended] / mean[d.clean])
                if mean[d.clean] and mean[d.defended]
                else None,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- driver
def n_computed(name: str, df: pd.DataFrame) -> int | None:
    """Rows of a checkpoint-dependent table that were computed (not ``skipped``).

    Args:
        name: Output table name.
        df: The table.

    Returns:
        The count for ``transfer`` / ``vocab_hypothesis``, None for other tables.
    """
    if name == "transfer":
        return int((~df["skipped"].astype(bool)).sum())
    if name == "vocab_hypothesis":
        return int((~df["scope"].astype(str).str.startswith("skipped")).sum())
    return None


def check_not_degraded(out: Path, outputs: dict[str, pd.DataFrame]) -> None:
    """Refuse to replace checkpoint-dependent tables with ones that computed fewer rows.

    ``transfer`` and ``vocab_hypothesis`` skip models whose checkpoint is not local, so a run
    on a machine with fewer checkpoints would silently overwrite results with ``skipped`` rows.

    Args:
        out: Output folder holding the existing tables.
        outputs: The new tables, by name.

    Raises:
        RuntimeError: If a new table has fewer computed rows than the existing one.
    """
    for name, df in outputs.items():
        new, path = n_computed(name, df), out / f"{name}.csv"
        if new is None or not path.exists():
            continue
        old = n_computed(name, pd.read_csv(path))
        if old is not None and new < old:
            raise RuntimeError(
                f"{name}: {new} computed rows vs {old} in {path} (checkpoints missing here); "
                "nothing written. Pass --force to replace it anyway."
            )


def write_analysis(cfg: AnalysisConfig, repo_root: Path, force: bool = False) -> Path:
    """Run every analysis and write the derived files.

    Args:
        cfg: Analysis config.
        repo_root: Repository root.
        force: Write even if a checkpoint-dependent table would lose computed rows.

    Returns:
        The output folder.

    Raises:
        FileNotFoundError: If the BiLSTM checkpoints of the vocabulary hypothesis are missing.
    """
    from models.utils import load_defense_config

    stats = load_defense_config(repo_root / "configs" / "defenses.yaml").statistics
    results_root, attack_root = repo_root / "results", repo_root / "results" / "attacks"
    checkpoint_root = repo_root / "checkpoints"
    defense_data = repo_root / "data" / "processed" / cfg.dataset / "defenses"
    h = cfg.vocab_hypothesis
    missing = [
        p.relative_to(repo_root).as_posix()
        for p in (checkpoint_root / e / str(h.seed) / "vocab.json" for e in h.bilstm)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"src.analysis needs the BiLSTM checkpoints {missing} (git-ignored; train them with "
            "src.training, see README). The committed results/analysis/ were computed with them."
        )
    out = repo_root / cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    load = make_loader(results_root, attack_root)
    attacks = [a.key for a in cfg.attacks]
    defended = defended_experiments(repo_root / "configs")
    robustness = pd.read_csv(attack_root / "robustness_table.csv")
    comparisons = pd.read_csv(results_root / "defenses" / cfg.dataset / "comparisons.csv")
    preservation = label_preservation_by_attack(
        results_root
        / "labelling"
        / f"{cfg.dataset}_seed42"
        / "error_analysis"
        / "preservation_by_model_attack.csv"
    )

    outputs = {
        "capacity_comparisons": capacity_comparisons(
            cfg.capacity_pairs, cfg.seeds, attacks, load, stats
        ),
        "transitions": transitions_table(defended, [CLEAN_METRIC, *attacks], load),
        "effort": effort_table(defended, robustness),
        "at_label_noise": at_label_noise(defense_data, defended, preservation),
        "vocab_hypothesis": vocab_hypothesis(cfg, attack_root, checkpoint_root, defense_data),
        "capacity_hypothesis": capacity_hypothesis(defended, comparisons, results_root),
        "transfer": transfer_table(
            defended,
            cfg.transfer.attacks,
            attack_root,
            checkpoint_root,
            cfg.transfer.device,
            cfg.transfer.batch_size,
        ),
    }
    if not force:
        check_not_degraded(out, outputs)
    for name, df in outputs.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows -> {out / (name + '.csv')}")
    (out / "run.json").write_text(
        json.dumps(
            {
                "config": "configs/analysis.yaml",
                "seeds": cfg.seeds,
                "statistics": vars(stats),
                "failed_result_value": FAILED,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    import argparse

    from models.utils import REPO_ROOT, load_analysis_config

    parser = argparse.ArgumentParser(description="Phase 5 analysis of finished runs.")
    parser.add_argument("--config", default="configs/analysis.yaml")
    parser.add_argument(
        "--force",
        action="store_true",
        help="write even if transfer / vocab tables would lose rows (fewer local checkpoints)",
    )
    args = parser.parse_args(argv)
    cfg = load_analysis_config(REPO_ROOT / args.config)
    set_seed(cfg.seeds[0])
    write_analysis(cfg, REPO_ROOT, force=args.force)


if __name__ == "__main__":
    main()
