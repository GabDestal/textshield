"""Phase 4 defenses: adversarial training data and data augmentation (docs/phase4_defenses.md).

Usage:
    python -m src.defenses bt-pool --dataset-config configs/distilbert_sst2.yaml
    python -m src.defenses adversarial --config configs/distilbert_sst2.yaml [--seeds 42]
    python -m src.defenses eda --config configs/distilbert_sst2.yaml

Three generation stages, then training reads the result through :func:`apply_defense`:

1. ``bt-pool`` (model-independent): back-translates the source pool S once.
2. ``adversarial`` (per clean model and seed): attacks S with each recipe of
   ``configs/defenses.yaml`` against the clean checkpoint, until each recipe's share of
   ``pool_ratio x |train|`` successful adversarial examples is reached. Resumable.
3. ``eda`` (per clean model and seed): one EDA copy of each original that produced an
   adversarial example.

Everything goes to ``data/processed/<dataset>/defenses/`` with a manifest of what produced it,
and is committed: the attack search and beam search are not bit-reproducible across hardware,
so every defended model pins the hash of exactly what it was trained on.

Design choices:

* **One source pool S** (train phrases of at least ``min_words`` words, shuffled once). Each
  recipe walks its own interleaved stream of S, so a phrase produces at most one adversarial
  example. EDA and back-translation augment exactly the originals of the adversarial examples
  of the same (model, seed). The three defenses therefore differ only in how the added text
  was made, not in which phrases or how many.
* **Static, one round**: examples are generated once against the clean model of the same seed.
* **Nested ratios**: the 10% pool is generated once; a smaller ratio takes, per recipe, a prefix
  of a fixed seeded permutation, so the 2.5% set is inside the 5% set, which is inside the 10% set.
* **Gold labels**: every added example keeps the label of its source phrase.
* **Held-out guard**: an added text equal to a validation or test text is dropped (leakage).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.utils import (
    AttackSuiteConfig,
    DefenseSuiteConfig,
    EdaConfig,
    ExperimentConfig,
    SourcePoolConfig,
    load_attack_config,
    load_config,
    load_defense_config,
    resolve_path,
    save_json,
    set_seed,
)
from src.evaluation import FAILED, SKIPPED, SUCCESS
from src.preprocessing import LABEL_COL, TEXT_COL, fingerprint

DEFENSE_DIR = "defenses"
BT_POOL = "backtranslation_pool"
ADV_FILE, EDA_FILE, MANIFEST = "adversarial.csv", "eda.csv", "manifest.json"
Augmenter = Callable[[str], list[str]]


# --------------------------------------------------------------------------- shared pieces
def source_pool(train: pd.DataFrame, cfg: SourcePoolConfig) -> pd.DataFrame:
    """The source phrases S: eligible train phrases, shuffled once, first ``cfg.size`` kept.

    Args:
        train: Clean training split (``orig_idx``, ``text``, ``label``).
        cfg: Source pool settings.

    Returns:
        ``source_pos`` (position in S), ``orig_idx``, ``text``, ``label``.
    """
    eligible = train[train[TEXT_COL].str.split().str.len() >= cfg.min_words]
    perm = np.random.default_rng(cfg.seed).permutation(len(eligible))[: cfg.size]
    pool = eligible.iloc[perm][["orig_idx", TEXT_COL, LABEL_COL]].reset_index(drop=True)
    return pool.assign(source_pos=np.arange(len(pool)))[
        ["source_pos", "orig_idx", TEXT_COL, LABEL_COL]
    ]


def n_added(n_train: int, ratio: float) -> int:
    """Number of added examples for a ratio of the clean training set.

    Args:
        n_train: Clean training set size.
        ratio: Added / clean.

    Returns:
        ``round(ratio * n_train)``.
    """
    return int(round(ratio * n_train))


def recipe_shares(n: int, recipes: Sequence[str]) -> dict[str, int]:
    """Split ``n`` examples equally over recipes (remainder to the first ones).

    Args:
        n: Total.
        recipes: Recipe names, in config order.

    Returns:
        ``{recipe: share}`` summing to ``n``.
    """
    q, r = divmod(n, len(recipes))
    return {name: q + (i < r) for i, name in enumerate(recipes)}


def recipe_stream(pool: pd.DataFrame, recipes: Sequence[str], recipe: str) -> pd.DataFrame:
    """The interleaved part of S one recipe attacks (disjoint across recipes).

    Args:
        pool: Source pool.
        recipes: All recipes, in config order.
        recipe: This recipe.

    Returns:
        Rows ``k, k + R, k + 2R, ...`` of the pool, ``k`` = the recipe's position.
    """
    return pool.iloc[list(recipes).index(recipe) :: len(recipes)]


def defense_root(cfg: ExperimentConfig) -> Path:
    """Where generated defense data of a dataset lives.

    Args:
        cfg: Any experiment config of the dataset.

    Returns:
        ``data/processed/<dataset>/defenses``.
    """
    return resolve_path(cfg.data.processed_dir) / cfg.data.dataset / DEFENSE_DIR


def file_sha256(path: Path) -> str:
    """Hash of a file's bytes (pins exactly which generated file a model was trained on).

    Args:
        path: The file.

    Returns:
        Hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_manifest(path: Path) -> dict[str, Any] | None:
    """Read a JSON manifest if it exists.

    Args:
        path: Manifest path.

    Returns:
        The parsed JSON, or ``None``.
    """
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# --------------------------------------------------------------------------- adversarial
def generate_adversarial(
    stream: pd.DataFrame,
    recipe_name: str,
    attack: Any,
    query_budget: int,
    seed: int,
    n_target: int,
    partial: Path,
    time_limit_s: float,
    max_new: int | None = None,
) -> bool:
    """Attack a recipe's stream in order until ``n_target`` successes (resumable).

    Each phrase is attacked with its own seed (training seed, source position) after clearing
    TextAttack's caches, as in ``src.attacks``: a resumed generation equals an uninterrupted one.

    Args:
        stream: The recipe's stream of the source pool.
        recipe_name: Recipe name (stored in each record).
        attack: Built TextAttack attack, or a zero-argument factory returning one (built only
            if there is work left).
        query_budget: The attack's query budget (flags exhausted budgets).
        seed: Training seed of the clean model.
        n_target: Successful examples wanted.
        partial: ``<recipe>.partial.jsonl``, appended one record per attacked phrase.
        time_limit_s: Stop (resumable) after this many seconds.
        max_new: Attack at most this many new phrases in this call (smoke tests).

    Returns:
        ``True`` when done (target reached or stream exhausted), ``False`` if stopped early.
    """
    from src.attacks import _read_partial, example_seed, result_record

    records = _read_partial(partial)
    n_succ = sum(r["result"] == SUCCESS for r in records)
    done = {r["source_pos"] for r in records}
    todo = stream[~stream["source_pos"].isin(done)]
    if n_succ >= n_target or todo.empty:
        return True
    if callable(attack) and not hasattr(attack, "attack"):
        attack = attack()
    t_start = time.time()
    with open(partial, "a", encoding="utf-8") as fh:
        for n_new, row in enumerate(todo.itertuples(index=False)):
            if n_succ >= n_target:
                break
            if time.time() - t_start > time_limit_s or (max_new is not None and n_new >= max_new):
                print(f"[{partial}] stopped at {n_succ}/{n_target}; re-run to resume", flush=True)
                return False
            t0 = time.time()
            set_seed(example_seed(seed, int(row.source_pos)))
            attack.clear_cache()
            res = attack.attack(str(row.text), int(row.label))
            r = result_record(res, int(row.source_pos), int(row.orig_idx), query_budget, 0.0)
            rec = {
                "source_pos": r["subset_idx"],
                "orig_idx": r["test_idx"],
                "recipe": recipe_name,
                "result": r["result"],
                "label": r["label"],
                "original_text": r["original_text"],
                "perturbed_text": r["perturbed_text"],
                "n_words_changed": r["n_words_changed"],
                "pct_words_perturbed": r["pct_words_perturbed"],
                "num_queries": r["num_queries"],
                "time_s": time.time() - t0,
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n_succ += rec["result"] == SUCCESS
            if (n_new + 1) % 500 == 0:
                print(f"  {recipe_name}: {n_succ}/{n_target} after {n_new + 1} new", flush=True)
    return True


def adversarial_run_info(
    base_experiment: str,
    seed: int,
    ckpt_sha256: str,
    pool: pd.DataFrame,
    dsuite: DefenseSuiteConfig,
    asuite: AttackSuiteConfig,
    targets: dict[str, int],
) -> dict[str, Any]:
    """Everything that defines a generation (pinned in ``run.json``; resuming must match).

    Args:
        base_experiment: Clean experiment attacked.
        seed: Its training seed.
        ckpt_sha256: Hash of the attacked checkpoint.
        pool: Source pool.
        dsuite: Defense settings.
        asuite: Attack settings (recipes, budget).
        targets: Successes wanted per recipe.

    Returns:
        JSON-serialisable definition.
    """
    return {
        "base_experiment": base_experiment,
        "seed": seed,
        "checkpoint_sha256": ckpt_sha256,
        "source_sha256": fingerprint(pool),
        "source": dataclasses.asdict(dsuite.source),
        "pool_ratio": dsuite.pool_ratio,
        "recipes": [dataclasses.asdict(asuite.recipe(r)) for r in dsuite.adversarial.recipes],
        "targets": targets,
        "query_budget": asuite.query_budget,
        "textattack_version": version("textattack"),
    }


def finalize_adversarial(out_dir: Path, recipes: Sequence[str], run_info: dict[str, Any]) -> dict:
    """Merge the recipes' attempts into ``attempts.csv`` + ``adversarial.csv`` + manifest.

    Args:
        out_dir: ``defenses/adversarial/<base>/<seed>``.
        recipes: Recipes, in config order.
        run_info: The run definition.

    Returns:
        The manifest.

    Raises:
        FileExistsError: If ``adversarial.csv`` exists.
    """
    from src.attacks import _read_partial

    if (out_dir / ADV_FILE).exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir / ADV_FILE}")
    attempts = pd.DataFrame(
        [r for name in recipes for r in _read_partial(out_dir / f"{name}.partial.jsonl")]
    )
    succ = attempts[attempts["result"] == SUCCESS]
    adv = succ.rename(columns={"perturbed_text": TEXT_COL})[
        ["source_pos", "orig_idx", "recipe", TEXT_COL, LABEL_COL, "original_text"]
        + ["n_words_changed", "pct_words_perturbed"]
    ].sort_values("source_pos")
    stats = {}
    for name in recipes:
        a = attempts[attempts["recipe"] == name]
        n = {k: int((a["result"] == k).sum()) for k in (SUCCESS, FAILED, SKIPPED)}
        stats[name] = {
            "attempted": len(a),
            **n,
            "attack_success_rate": n[SUCCESS] / max(1, n[SUCCESS] + n[FAILED]),
            "target": run_info["targets"][name],
            "shortfall": max(0, run_info["targets"][name] - n[SUCCESS]),
            "mean_queries": float(a["num_queries"].mean()),
            "time_s": float(a["time_s"].sum()),
        }
    attempts.to_csv(out_dir / "attempts.csv", index=False)
    adv.to_csv(out_dir / ADV_FILE, index=False)
    manifest = {
        "run": run_info,
        "per_recipe": stats,
        "n_adversarial": len(adv),
        "adversarial_sha256": file_sha256(out_dir / ADV_FILE),
    }
    save_json(manifest, out_dir / MANIFEST)
    for name in recipes:
        (out_dir / f"{name}.partial.jsonl").unlink()
    short = {k: v["shortfall"] for k, v in stats.items() if v["shortfall"]}
    print(
        f"[{out_dir}] {len(adv)} adversarial examples" + (f"; SHORTFALL {short}" if short else "")
    )
    return manifest


def run_adversarial(
    classifier: Any,
    train: pd.DataFrame,
    base_experiment: str,
    seed: int,
    ckpt_sha256: str,
    out_dir: Path,
    dsuite: DefenseSuiteConfig,
    asuite: AttackSuiteConfig,
    attack_factory: Callable[[str], Any] | None = None,
    max_new: int | None = None,
) -> dict[str, Any] | None:
    """Generate the adversarial pool of one (clean model, seed); resumable, never overwritten.

    Args:
        classifier: The clean model.
        train: Clean training split.
        base_experiment: Its experiment name.
        seed: Its training seed.
        ckpt_sha256: Hash of its checkpoint.
        out_dir: ``defenses/adversarial/<base>/<seed>``.
        dsuite: Defense settings.
        asuite: Attack settings.
        attack_factory: ``recipe -> attack`` (tests); default ``src.attacks.build_attack``.
        max_new: Smoke tests: at most this many new phrases per recipe.

    Returns:
        The manifest, or ``None`` if generation stopped early and must be resumed.

    Raises:
        RuntimeError: If finished or partial results come from a different definition.
    """
    from src.attacks import _check_or_write_run_info, build_attack

    pool = source_pool(train, dsuite.source)
    recipes = dsuite.adversarial.recipes
    targets = recipe_shares(n_added(len(train), dsuite.pool_ratio), recipes)
    run_info = adversarial_run_info(
        base_experiment, seed, ckpt_sha256, pool, dsuite, asuite, targets
    )
    done = _load_manifest(out_dir / MANIFEST)
    if done is not None:
        if done["run"] != run_info:
            raise RuntimeError(f"{out_dir} was generated with a different definition; archive it")
        print(f"[{out_dir}] already generated: skip")
        return done
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_or_write_run_info(out_dir / "run.json", run_info)
    factory = attack_factory or (lambda r: build_attack(classifier, asuite.recipe(r), asuite))
    complete = True
    for name in recipes:
        print(f"[{out_dir}] {name}: target {targets[name]}", flush=True)
        complete &= generate_adversarial(
            recipe_stream(pool, recipes, name),
            name,
            lambda name=name: factory(name),
            asuite.query_budget,
            seed,
            targets[name],
            out_dir / f"{name}.partial.jsonl",
            dsuite.adversarial.time_limit_s,
            max_new,
        )
    return finalize_adversarial(out_dir, recipes, run_info) if complete else None


# --------------------------------------------------------------------------- EDA
def generate_eda(originals: pd.DataFrame, augment: Augmenter, seed: int) -> pd.DataFrame:
    """One EDA copy per original phrase, seeded per phrase (order-independent).

    Args:
        originals: ``source_pos``, ``orig_idx``, ``original_text``, ``label``.
        augment: ``text -> augmented texts`` (the first is kept).
        seed: Training seed of the matching adversarial pool.

    Returns:
        ``source_pos``, ``orig_idx``, ``text``, ``label``, ``unchanged``.
    """
    from src.attacks import example_seed

    rows = []
    for r in originals.itertuples(index=False):
        set_seed(example_seed(seed, int(r.source_pos)))
        outs = augment(str(r.original_text))
        new = outs[0] if outs else str(r.original_text)
        rows.append(
            {
                "source_pos": int(r.source_pos),
                "orig_idx": int(r.orig_idx),
                TEXT_COL: new,
                LABEL_COL: int(r.label),
                "unchanged": new == r.original_text,
            }
        )
    return pd.DataFrame(rows)


def eda_augmenter(cfg: EdaConfig) -> Augmenter:
    """TextAttack's EDA (synonym replacement, random insertion, swap and deletion).

    Args:
        cfg: EDA settings.

    Returns:
        ``text -> augmented texts``.
    """
    from textattack.augmentation import EasyDataAugmenter

    aug = EasyDataAugmenter(
        pct_words_to_swap=cfg.pct_words_to_swap,
        transformations_per_example=cfg.transformations_per_example,
    )
    return aug.augment


def run_eda(
    adv_dir: Path, out_dir: Path, cfg: EdaConfig, seed: int, augment: Augmenter | None = None
) -> dict[str, Any]:
    """EDA copies of the originals of one adversarial pool (never overwritten).

    Args:
        adv_dir: The finished adversarial pool of the same (model, seed).
        out_dir: ``defenses/eda/<base>/<seed>``.
        cfg: EDA settings.
        seed: Training seed.
        augment: Augmenter (tests); default :func:`eda_augmenter`.

    Returns:
        The manifest.

    Raises:
        FileNotFoundError: If the adversarial pool is not finished.
        RuntimeError: If existing EDA data was made from another pool or with other settings.
    """
    adv_manifest = _load_manifest(adv_dir / MANIFEST)
    if adv_manifest is None:
        raise FileNotFoundError(f"{adv_dir} not generated yet: run `src.defenses adversarial`")
    info = {
        "adversarial_sha256": adv_manifest["adversarial_sha256"],
        "eda": dataclasses.asdict(cfg),
        "seed": seed,
        "textattack_version": version("textattack"),
    }
    done = _load_manifest(out_dir / MANIFEST)
    if done is not None:
        if done["run"] != info:
            raise RuntimeError(f"{out_dir} was made from another pool or settings; archive it")
        return done
    adv = pd.read_csv(adv_dir / ADV_FILE, keep_default_na=False)
    t0 = time.time()
    eda = generate_eda(adv, augment or eda_augmenter(cfg), seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    eda.to_csv(out_dir / EDA_FILE, index=False)
    manifest = {
        "run": info,
        "n": len(eda),
        "n_unchanged": int(eda["unchanged"].sum()),
        "time_s": time.time() - t0,
        "eda_sha256": file_sha256(out_dir / EDA_FILE),
    }
    save_json(manifest, out_dir / MANIFEST)
    print(f"[{out_dir}] {len(eda)} EDA copies ({manifest['n_unchanged']} unchanged)")
    return manifest


# --------------------------------------------------------------------------- back-translation
def build_bt_pool(
    pool: pd.DataFrame,
    translator: Callable[[list[str], str, str], list[list[str]]],
    pivots: Sequence[str],
    seed: int,
) -> pd.DataFrame:
    """Top-1 round-trip translation of every source phrase, through one drawn pivot each.

    Args:
        pool: Source pool.
        translator: ``(texts, src, tgt) -> hypotheses per text`` (first = best).
        pivots: Pivot languages.
        seed: Seed of the pivot draw.

    Returns:
        ``source_pos``, ``orig_idx``, ``pivot``, ``text``, ``label``, ``unchanged``.
    """
    from src.backtranslation import SOURCE_LANG, detokenize, retokenize

    piv = np.random.default_rng(seed).choice(list(pivots), size=len(pool))
    out = pool.assign(pivot=piv, back=pool[TEXT_COL])
    for p in pivots:
        sel = piv == p
        if not sel.any():
            continue
        natural = [detokenize(t) for t in pool.loc[sel, TEXT_COL]]
        mid = [h[0] for h in translator(natural, SOURCE_LANG, p)]
        back = [
            retokenize(h[0]) if h and h[0].strip() else "" for h in translator(mid, p, SOURCE_LANG)
        ]
        out.loc[sel, "back"] = back
    empty = out["back"].str.strip() == ""
    out.loc[empty, "back"] = out.loc[empty, TEXT_COL]  # failed translation: keep the original
    return pd.DataFrame(
        {
            "source_pos": out["source_pos"],
            "orig_idx": out["orig_idx"],
            "pivot": out["pivot"],
            TEXT_COL: out["back"],
            LABEL_COL: out[LABEL_COL],
            "unchanged": out["back"] == out[TEXT_COL],
        }
    )


def run_bt_pool(
    train: pd.DataFrame,
    root: Path,
    dsuite: DefenseSuiteConfig,
    asuite: AttackSuiteConfig,
    translator: Callable[[list[str], str, str], list[list[str]]] | None = None,
) -> dict[str, Any]:
    """Back-translate the source pool once (model-independent; never overwritten).

    Args:
        train: Clean training split.
        root: ``data/processed/<dataset>/defenses``.
        dsuite: Defense settings.
        asuite: Attack settings (MarianMT model names of the back-translation attack).
        translator: Translator (tests); default MarianMT with ``dsuite.backtranslation``.

    Returns:
        The manifest.

    Raises:
        RuntimeError: If an existing pool was built from a different source pool.
    """
    pool = source_pool(train, dsuite.source)
    bt = dsuite.backtranslation
    info = {
        "source_sha256": fingerprint(pool),
        "source": dataclasses.asdict(dsuite.source),
        "backtranslation": dataclasses.asdict(bt),
    }
    path, mpath = root / f"{BT_POOL}.parquet", root / f"{BT_POOL}.json"
    done = _load_manifest(mpath)
    if done is not None:
        if done["run"] != info:
            raise RuntimeError(f"{path} was built from another source pool; archive it")
        return done
    revisions: dict[str, str] = {}
    if translator is None:
        from src.backtranslation import MarianTranslator

        if asuite.backtranslation is None:
            raise ValueError("configs/attacks.yaml needs its backtranslation section (models)")
        marian = MarianTranslator(
            dataclasses.replace(
                asuite.backtranslation,
                num_beams=bt.num_beams,
                num_return_sequences=1,
                batch_size=bt.batch_size,
            )
        )
        translator, revisions = marian, marian.revisions
    t0 = time.time()
    df = build_bt_pool(pool, translator, bt.pivots, dsuite.source.seed)
    root.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    manifest = {
        "run": info,
        "model_revisions": revisions,
        "n": len(df),
        "n_unchanged": int(df["unchanged"].sum()),
        "pivot_counts": df["pivot"].value_counts().to_dict(),
        "time_s": time.time() - t0,
        "pool_sha256": file_sha256(path),
    }
    save_json(manifest, mpath)
    print(f"[{path}] {len(df)} back-translations ({manifest['n_unchanged']} unchanged)")
    return manifest


# --------------------------------------------------------------------------- training data
def nested_subset(adv: pd.DataFrame, k: int, recipes: Sequence[str], seed: int) -> pd.DataFrame:
    """``k`` adversarial examples, equal shares per recipe, nested across ``k``.

    Each recipe's examples get one fixed permutation (independent of ``k``) and the first
    ``share`` are taken, so a smaller ``k`` always selects a subset of a larger one.

    Args:
        adv: The adversarial pool (``adversarial.csv``).
        k: Examples wanted.
        recipes: Recipes, in config order.
        seed: Subset seed.

    Returns:
        The selected rows (fewer than ``k`` if a recipe has a shortfall), by ``source_pos``.
    """
    parts = []
    for i, (name, share) in enumerate(recipe_shares(k, recipes).items()):
        g = adv[adv["recipe"] == name].sort_values("source_pos")
        perm = np.random.default_rng([seed, i]).permutation(len(g))
        parts.append(g.iloc[perm[:share]])
    return pd.concat(parts).sort_values("source_pos").reset_index(drop=True)


def apply_defense(
    cfg: ExperimentConfig,
    seed: int,
    splits: dict[str, pd.DataFrame],
    dsuite: DefenseSuiteConfig | None = None,
    root: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Add the defense's examples to the training split.

    Args:
        cfg: Defended experiment config.
        seed: Training seed (selects the same-seed adversarial pool).
        splits: Clean splits.
        dsuite: Defense settings (default ``configs/defenses.yaml``).
        root: Defense data root (default :func:`defense_root`).

    Returns:
        ``(splits with the augmented train split, info logged in metrics.json)``.

    Raises:
        ValueError: If ``cfg`` has no defense.
        FileNotFoundError: If the needed generated data does not exist.
    """
    d = cfg.defense
    if d is None:
        raise ValueError(f"{cfg.experiment_name} has no defense section")
    dsuite = dsuite or load_defense_config(resolve_path("configs/defenses.yaml"))
    root = root or defense_root(cfg)
    train = splits["train"]
    adv_dir = root / "adversarial" / d.base_experiment / str(seed)
    adv_manifest = _load_manifest(adv_dir / MANIFEST)
    if adv_manifest is None:
        raise FileNotFoundError(f"{adv_dir}: run `python -m src.defenses adversarial` first")
    adv = pd.read_csv(adv_dir / ADV_FILE, keep_default_na=False)
    k = n_added(len(train), d.ratio)
    chosen = nested_subset(adv, k, dsuite.adversarial.recipes, dsuite.subset_seed)
    sources: dict[str, str] = {"adversarial_sha256": file_sha256(adv_dir / ADV_FILE)}
    if d.type == "adversarial":
        add = chosen
    elif d.type == "eda":
        path = root / "eda" / d.base_experiment / str(seed) / EDA_FILE
        if not path.exists():
            raise FileNotFoundError(f"{path}: run `python -m src.defenses eda` first")
        eda = pd.read_csv(path, keep_default_na=False)
        add = eda[eda["source_pos"].isin(chosen["source_pos"])]
        sources["eda_sha256"] = file_sha256(path)
    else:
        path = root / f"{BT_POOL}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run `python -m src.defenses bt-pool` first")
        pool = pd.read_parquet(path)
        add = pool[pool["source_pos"].isin(chosen["source_pos"])]
        sources["backtranslation_pool_sha256"] = file_sha256(path)
    held_out = set(splits["val"][TEXT_COL]) | set(splits["test"][TEXT_COL])
    leak = add[TEXT_COL].isin(held_out)
    add = add[~leak]
    new_train = pd.concat([train, add[["orig_idx", TEXT_COL, LABEL_COL]]], ignore_index=True)
    info = {
        **dataclasses.asdict(d),
        "n_train_clean": len(train),
        "n_requested": k,
        "n_added": len(add),
        "n_dropped_heldout": int(leak.sum()),
        "n_unchanged": int(add["unchanged"].sum()) if "unchanged" in add else None,
        "per_recipe": chosen["recipe"].value_counts().to_dict(),
        "sources": sources,
        "additions_sha256": fingerprint(add),
        "train_clean_sha256": fingerprint(train),
    }
    print(
        f"[{cfg.experiment_name} seed={seed}] defense {d.type} {d.ratio}: "
        f"+{len(add)} examples ({k} requested)"
    )
    return {**splits, "train": new_train}, info


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Raises:
        SystemExit: Exit code 1 if adversarial generation is unfinished (re-run to resume).
    """
    parser = argparse.ArgumentParser(description="Generate Phase 4 defense training data.")
    parser.add_argument("stage", choices=["bt-pool", "adversarial", "eda"])
    parser.add_argument("--config", required=True, help="clean model config (or any, bt-pool)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="default: all")
    parser.add_argument("--defense-config", default="configs/defenses.yaml")
    parser.add_argument("--attack-config", default="configs/attacks.yaml")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new", type=int, default=None, help="smoke test: N new phrases")
    args = parser.parse_args(argv)

    from src.preprocessing import load_processed

    cfg = load_config(resolve_path(args.config))
    if cfg.defense is not None:
        parser.error("--config must be the clean model's config, not a defended one")
    dsuite = load_defense_config(resolve_path(args.defense_config))
    asuite = load_attack_config(resolve_path(args.attack_config))
    train = load_processed(cfg.data.dataset, cfg.data.processed_dir)["train"]
    root = defense_root(cfg)
    set_seed(dsuite.source.seed)
    if args.stage == "bt-pool":
        run_bt_pool(train, root, dsuite, asuite)
        return
    unfinished = []
    for seed in args.seeds or cfg.seeds:
        sub = Path(cfg.experiment_name) / str(seed)
        if args.stage == "eda":
            run_eda(root / "adversarial" / sub, root / "eda" / sub, dsuite.eda, seed)
            continue
        from src.attacks import checkpoint_sha256, ensure_nltk_resources, keep_tensorflow_on_cpu
        from src.inference import load_classifier

        keep_tensorflow_on_cpu()
        ensure_nltk_resources()
        ckpt = resolve_path(args.checkpoint_root) / cfg.experiment_name / str(seed)
        set_seed(seed)
        clf = load_classifier(ckpt, device=args.device)
        out = run_adversarial(
            clf,
            train,
            cfg.experiment_name,
            seed,
            checkpoint_sha256(ckpt),
            root / "adversarial" / sub,
            dsuite,
            asuite,
            max_new=args.max_new,
        )
        if out is None:
            unfinished.append(seed)
    if unfinished:
        print(f"unfinished seeds (re-run to resume): {unfinished}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
