"""Environment check: run one TextAttack recipe on a few examples from the attack subset.

Verifies that TextAttack, its TensorFlow-Hub sentence encoder (TextFooler's USE constraint),
the counter-fitted embeddings and a Hugging Face model wrapper all work together.

Usage:
    python -m scripts.smoke_textattack --config configs/smoke_textattack.yaml
"""

from __future__ import annotations

import argparse
from typing import Any

import yaml

from models.utils import resolve_path, set_seed
from src.preprocessing import load_processed

RECIPES = {"textfooler": "TextFoolerJin2019"}


def run(cfg: dict[str, Any]) -> list[Any]:
    """Attack the first ``num_examples`` rows of the attack subset.

    Args:
        cfg: Parsed smoke-test config.

    Returns:
        The list of TextAttack ``AttackResult`` objects.
    """
    import textattack
    import transformers
    from textattack import attack_recipes

    set_seed(cfg["seed"])
    subset = load_processed(cfg["dataset"], cfg["processed_dir"])["attack_subset"]
    rows = subset.head(cfg["num_examples"])
    dataset = textattack.datasets.Dataset(list(zip(rows["text"], rows["label"], strict=True)))

    model = transformers.AutoModelForSequenceClassification.from_pretrained(cfg["model_name"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg["model_name"])
    wrapper = textattack.models.wrappers.HuggingFaceModelWrapper(model, tokenizer)

    attack = getattr(attack_recipes, RECIPES[cfg["recipe"]]).build(wrapper)
    args = textattack.AttackArgs(
        num_examples=cfg["num_examples"], random_seed=cfg["seed"], disable_stdout=True
    )
    return textattack.Attacker(attack, dataset, args).attack_dataset()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description="TextAttack smoke test.")
    parser.add_argument("--config", default="configs/smoke_textattack.yaml")
    args = parser.parse_args(argv)
    with open(resolve_path(args.config), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for r in run(cfg):
        print(f"\n[{type(r).__name__}] queries={r.num_queries}")
        print(r.diff_color(color_method=None))


if __name__ == "__main__":
    main()
