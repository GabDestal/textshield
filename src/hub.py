"""Publish the demo checkpoints to the Hugging Face Hub, with model cards built from results.

Every number in a card is read from committed results files (no hand-typed numbers), and a
checkpoint is only uploaded if it hashes to the ``checkpoint_sha256`` its attack runs recorded,
so the published model is the one the report's numbers come from. Files and card go up in one
commit; its hash is the revision ``configs/demo.yaml`` pins.

Usage:
    python -m src.hub card distilbert_sst2 --out card.md      # preview one card
    python -m src.hub publish                                  # upload every model in hub.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from models.utils import (
    REPO_ROOT,
    HubConfig,
    HubModelConfig,
    checkpoint_sha256,
    load_attack_config,
    load_config,
    load_hub_config,
    set_seed,
)

ATTACK_NAMES = {
    "deepwordbug": "DeepWordBug (character)",
    "textfooler": "TextFooler (word)",
    "pwws": "PWWS (word)",
    "backtranslation": "Back-translation (sentence)",
}


def recorded_sha256(root: Path, experiment: str, seed: int) -> str:
    """The checkpoint hash every committed attack run of a model recorded.

    Args:
        root: Repository root.
        experiment: Experiment name.
        seed: Training seed.

    Returns:
        The single recorded hash.

    Raises:
        ValueError: If there are no attack runs or they disagree.
    """
    runs = sorted((root / "results" / "attacks" / experiment).glob(f"*/{seed}/run.json"))
    hashes = {json.loads(r.read_text(encoding="utf-8"))["checkpoint_sha256"] for r in runs}
    if len(hashes) != 1:
        raise ValueError(f"{experiment}/{seed}: expected one recorded hash, got {sorted(hashes)}")
    return hashes.pop()


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def defense_rows(root: Path, experiment: str) -> list[dict[str, str]]:
    """Defended − clean accuracy per metric over all seeds (paired bootstrap, Holm).

    Args:
        root: Repository root.
        experiment: Defended experiment name.

    Returns:
        One row per metric (clean test set, then each attack).
    """
    comp = pd.read_csv(root / "results" / "defenses" / "sst2" / "comparisons.csv")
    comp = comp[comp["defended"] == experiment]
    names = {"clean": "Clean test accuracy"} | ATTACK_NAMES
    return [
        {
            "Metric": names[r.metric],
            "Clean model": _pct(r.clean_acc),
            "This model": _pct(r.defended_acc),
            "Difference, pp [95% CI]": f"{100 * r.diff:+.1f} "
            f"[{100 * r.diff_lo:+.1f}, {100 * r.diff_hi:+.1f}]",
            "Significant (Holm)": "yes" if r.significant else "no",
        }
        for r in comp.itertuples()
    ]


def robustness_rows(root: Path, experiment: str, seed: int) -> list[dict[str, str]]:
    """Per-attack robustness of one checkpoint (its seed), plus the 3-seed means.

    Args:
        root: Repository root.
        experiment: Experiment name.
        seed: Training seed.

    Returns:
        One row per attack, values in percent as strings.
    """
    runs = pd.read_csv(root / "results" / "attacks" / "robustness_runs.csv")
    runs = runs[runs["model"] == experiment]
    rows = []
    for attack, name in ATTACK_NAMES.items():
        r = runs[runs["attack"] == attack]
        if r.empty:
            continue
        own = r[r["seed"] == seed].iloc[0]
        valid = own["valid_attack_success_rate"]
        rows.append(
            {
                "Attack": name,
                "Accuracy under attack": _pct(own["accuracy_under_attack"]),
                "ASR": _pct(own["attack_success_rate"]),
                "Valid ASR": "—" if pd.isna(valid) else _pct(valid),
                "Words perturbed": f"{own['avg_pct_words_perturbed']:.1f}",
                "ASR, 3-seed mean": _pct(r["attack_success_rate"].mean()),
            }
        )
    return rows


def _table(rows: list[dict[str, str]]) -> str:
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r[h] for h in head) + " |" for r in rows]
    return "\n".join(lines)


def _training_section(root: Path, experiment: str, seed: int) -> str:
    cfg = load_config(root / "configs" / f"{experiment}.yaml")
    t = cfg.training
    text = (
        f"Fine-tuned from `{cfg.model.name}` on the SST-2 train split (GLUE, 66,977 phrase-level "
        f"examples after de-duplication and leakage removal), seed {seed}. {t.epochs} epochs, "
        f"batch {t.batch_size}, learning rate {t.learning_rate:g}, weight decay "
        f"{t.weight_decay:g}, warm-up {t.warmup_ratio:g}, max length {cfg.data.max_length}, "
        f"fp16, model selection on GLUE validation (872 sentences) accuracy with early stopping "
        f"(patience {t.early_stopping_patience} evaluations). Config: `configs/{experiment}.yaml`."
    )
    if cfg.defense is None:
        return text
    d = _json(root / "results" / experiment / str(seed) / "metrics.json")["defense"]
    recipes = ", ".join(
        f"{n:,} {ATTACK_NAMES[k].split(' ')[0]}" for k, n in d["per_recipe"].items()
    )
    base = cfg.defense.base_experiment
    pool = root / "data" / "processed" / "sst2" / "defenses" / "adversarial" / base / str(seed)
    min_words = _json(pool / "manifest.json")["run"]["source"]["min_words"]
    noise = pd.read_csv(root / "results" / "analysis" / "sst2" / "at_label_noise.csv")
    noise = noise[(noise["clean"] == base) & (noise["seed"] == seed)]
    share = noise["expected_mislabelled"].sum() / noise["n"].sum()
    return (
        text
        + f"\n\n**Adversarial training ({cfg.defense.ratio:.0%}):** the same recipe trained from "
        f"scratch on the clean train set plus {d['n_added']:,} adversarial examples ({recipes}), "
        f"generated once against the clean `{base}` seed-{seed} model from train phrases of at "
        f"least {min_words} words and labelled with the source phrase's gold label. From the "
        f"manual labels, about {share:.1%} of them are expected to have a changed true label "
        "(TextFooler often changes the meaning)."
    )


def model_card(hub: HubConfig, model: HubModelConfig, root: Path = REPO_ROOT) -> str:
    """Build the model card (Markdown with YAML metadata) of one checkpoint.

    Args:
        hub: Publishing settings.
        model: Which checkpoint.
        root: Repository root.

    Returns:
        The card text.
    """
    exp, seed = model.experiment, model.seed
    cfg = load_config(root / "configs" / f"{exp}.yaml")
    suite = load_attack_config(root / "configs" / "attacks.yaml")

    def test_metrics(s: int) -> dict[str, Any]:
        return _json(root / "results" / exp / str(s) / "metrics.json")["test"]

    metrics = test_metrics(seed)
    acc = pd.Series([test_metrics(s)["accuracy"] for s in cfg.seeds])
    seeds = "/".join(str(s) for s in cfg.seeds)
    first_run = sorted((root / "results" / "attacks" / exp).glob(f"*/{seed}/run.json"))[0]
    textattack_version = _json(first_run)["textattack_version"]
    labels = _json(
        root / "results" / "labelling" / "sst2_seed42" / "error_analysis" / "summary.json"
    )
    n_labels = labels["n_attack_rows"]
    defended = cfg.defense is not None
    title = (
        f"adversarially trained ({cfg.defense.ratio:.0%} AT)" if defended else "clean fine-tuning"
    )
    meta = (
        "---\n"
        f"license: {hub.license}\n"
        "language: en\n"
        "library_name: transformers\n"
        "pipeline_tag: text-classification\n"
        f"base_model: {hub.base_model}\n"
        "datasets:\n  - stanfordnlp/sst2\n  - SetFit/sst2\n"
        "tags:\n  - sentiment-analysis\n  - adversarial-robustness\n  - textattack\n"
        "---\n\n"
    )
    sections = [
        f"# TextShield: DistilBERT on SST-2, {title}",
        f"Checkpoint `{exp}` (seed {seed}) of [TextShield]({hub.github_url}), a study of "
        "adversarial robustness for text classification. It is one of the two models of the "
        "project's demo. Labels: `0` = negative, `1` = positive. Input: English, lower-cased "
        f"by the tokenizer, at most {cfg.data.max_length} tokens.",
        "```python\nfrom transformers import pipeline\n\n"
        'clf = pipeline("text-classification", model="<this repo>", revision="<commit>")\n'
        'clf("a gripping, beautifully acted film")\n```',
        "## Training\n\n" + _training_section(root, exp, seed),
        "## Evaluation\n\n"
        f"Test set: labelled sentence-level SST-2 test (`SetFit/sst2`, {metrics['n']:,} "
        f"sentences). This checkpoint: accuracy **{_pct(metrics['accuracy'])}%**, "
        f"macro-F1 {_pct(metrics['macro_f1'])}%. Over seeds {seeds}: "
        f"{_pct(acc.mean())} ± {_pct(acc.std())}% (mean ± std).\n\n"
        f"Robustness on a fixed random subset of {cfg.data.attack_subset_size} test sentences "
        f"(the same for every model), TextAttack {textattack_version}, query budget "
        f"{suite.query_budget:,}, this checkpoint. ASR = successful / attacked (correctly "
        "classified before the attack). **Valid ASR** = ASR × the attack's label-preservation "
        f"rate from {n_labels} manually labelled successful attacks (an adversarial example "
        "that changes the true sentiment is not a model error); back-translation has none. "
        "Percentages, words perturbed in %.\n\n"
        + _table(robustness_rows(root, exp, seed))
        + (
            "\n\n**Against the clean model** (all seeds; accuracy in %, paired bootstrap 95% CI "
            "of the seed-averaged per-example outcome, Holm-corrected over the project's "
            "defense comparisons):\n\n" + _table(defense_rows(root, exp))
            if defended
            else ""
        ),
        "## Limitations\n\n"
        "- Trained and evaluated on SST-2 only (English movie-review snippets): accuracy on other "
        "domains is unknown.\n"
        "- Not robust: word-level attacks still flip most correct predictions"
        + (
            "; adversarial training helps only against the word-level attacks (table above) "
            "and costs accuracy against back-translation paraphrases."
            if defended
            else "."
        )
        + "\n- Valid ASR uses one label-preservation rate per attack, pooled over models "
        f"({n_labels} labels in all), so it is an estimate.\n"
        "- A research artifact for a course project, not a production sentiment model.",
        "## Integrity\n\n"
        "The demo downloads this repository at a pinned commit and checks the SHA-256 over the "
        "checkpoint files (sorted relative paths + bytes, this card and `.gitattributes` "
        f"excluded): `{recorded_sha256(root, exp, seed)}`, the value recorded by every attack "
        f"run in `results/attacks/{exp}/*/{seed}/run.json`.",
        f"Code, results and report: {hub.github_url}",
    ]
    return meta + "\n\n".join(sections) + "\n"


def publish(hub: HubConfig, model: HubModelConfig, root: Path = REPO_ROOT) -> dict[str, Any]:
    """Upload one checkpoint and its card in a single commit.

    Args:
        hub: Publishing settings.
        model: Which checkpoint.
        root: Repository root.

    Returns:
        ``repo_id``, ``revision`` (commit hash) and ``sha256`` for ``configs/demo.yaml``.

    Raises:
        ValueError: If the local checkpoint is not the one the results were computed with.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    directory = root / "checkpoints" / model.experiment / str(model.seed)
    expected = recorded_sha256(root, model.experiment, model.seed)
    got = checkpoint_sha256(directory)
    if got != expected:
        raise ValueError(f"{directory}: sha256 {got} != recorded {expected}; not uploading")
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{model.repo_name}"
    api.create_repo(repo_id, repo_type="model", private=hub.private, exist_ok=True)
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    ops = [CommitOperationAdd(p.relative_to(directory).as_posix(), str(p)) for p in files]
    card = model_card(hub, model, root).replace("<this repo>", repo_id)
    ops.append(CommitOperationAdd("README.md", card.encode("utf-8")))
    info = api.create_commit(
        repo_id,
        operations=ops,
        commit_message=f"{model.experiment} seed {model.seed} (sha256 {expected[:12]})",
    )
    return {"repo_id": repo_id, "revision": info.oid, "sha256": expected}


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description="Publish demo checkpoints to the HF Hub.")
    parser.add_argument("command", choices=["card", "publish"])
    parser.add_argument("experiment", nargs="?", help="card: which experiment")
    parser.add_argument("--config", default="configs/hub.yaml")
    parser.add_argument("--out", default=None, help="card: write here instead of stdout")
    args = parser.parse_args(argv)
    hub = load_hub_config(REPO_ROOT / args.config)
    set_seed(hub.models[0].seed)
    if args.command == "card":
        (model,) = [m for m in hub.models if m.experiment == args.experiment]
        card = model_card(hub, model)
        if args.out:
            Path(args.out).write_text(card, encoding="utf-8")
        else:
            print(card)
        return
    for model in hub.models:
        print(json.dumps(publish(hub, model)))


if __name__ == "__main__":
    main()
