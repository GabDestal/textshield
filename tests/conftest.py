"""Shared fixtures: synthetic sentiment data and a tiny offline HF model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from transformers import (
    DistilBertConfig,
    DistilBertModel,
    DistilBertTokenizerFast,
)

from models.utils import REPO_ROOT, ExperimentConfig, load_config, load_raw_config

POS = ["good", "great", "fine", "lovely", "superb"]
NEG = ["bad", "awful", "poor", "boring", "dull"]
FILLER = ["the", "movie", "was", "really", "a", "plot", "and", "acting", "."]


def make_split(n: int, seed: int) -> pd.DataFrame:
    """Linearly separable toy sentiment data: label decided by one sentiment word."""
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    for _ in range(n):
        y = int(rng.integers(2))
        words = list(rng.choice(FILLER, size=int(rng.integers(2, 8))))
        words.insert(int(rng.integers(len(words) + 1)), str(rng.choice(POS if y else NEG)))
        texts.append(" ".join(words))
        labels.append(y)
    return pd.DataFrame({"orig_idx": range(n), "text": texts, "label": labels})


@pytest.fixture(scope="session")
def toy_splits() -> dict[str, pd.DataFrame]:
    return {"train": make_split(400, 0), "val": make_split(80, 1), "test": make_split(80, 2)}


@pytest.fixture(scope="session")
def tiny_hf_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-layer, 16-dim random DistilBERT + WordPiece tokenizer saved to disk (offline)."""
    d = tmp_path_factory.mktemp("tiny_hf")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(set(POS + NEG + FILLER))]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = DistilBertTokenizerFast(vocab_file=str(d / "vocab.txt"))
    cfg = DistilBertConfig(
        vocab_size=len(vocab),
        dim=16,
        n_layers=2,
        n_heads=2,
        hidden_dim=32,
        max_position_embeddings=64,
    )
    DistilBertModel(cfg).save_pretrained(d)  # encoder only, like a hub base checkpoint
    tok.save_pretrained(d)
    return d


def make_config(
    tmp_path: Path, base: str, overrides: dict[str, Any] | None = None
) -> ExperimentConfig:
    """Load a repo config, deep-apply small overrides, return the validated config."""
    raw = load_raw_config(REPO_ROOT / "configs" / base)

    def _apply(node: dict, upd: dict) -> None:
        for k, v in upd.items():
            if isinstance(v, dict) and isinstance(node.get(k), dict):
                _apply(node[k], v)
            else:
                node[k] = v

    _apply(raw, overrides or {})
    p = tmp_path / f"test_{base}"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(p)
