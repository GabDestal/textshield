"""Tests for src/backtranslation.py (stub translator: no MarianMT download)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.utils import REPO_ROOT, load_attack_config
from src.backtranslation import (
    build_cache,
    cache_paths,
    candidates_sha256,
    detokenize,
    generate_candidates,
    load_candidates,
    retokenize,
    roundtrip_rate,
)
from src.preprocessing import fingerprint

SUITE = load_attack_config(REPO_ROOT / "configs" / "attacks.yaml")
BT = SUITE.backtranslation


def stub_translator(texts: list[str], src: str, tgt: str) -> list[list[str]]:
    """en -> pivot tags the text; pivot -> en strips the tag and returns 3 variants."""
    if src == "en":
        return [[f"[{tgt}{r}] {t}" for r in range(3)] for t in texts]
    out = []
    for t in texts:
        plain = t.split("] ", 1)[1]
        out.append([plain, plain.replace("good", "fine"), plain.replace("good", "nice")])
    return out


def test_detokenize_retokenize() -> None:
    x = "it 's not bad , is it ? i do n't think so ."
    assert detokenize(x) == "It's not bad, is it? i don't think so."  # only the first letter
    assert retokenize(detokenize(x)) == x
    assert retokenize('He said "great" (twice).') == "he said `` great '' ( twice ) ."


def test_roundtrip_on_attack_subset() -> None:
    subset = pd.read_csv(REPO_ROOT / "data" / "processed" / "sst2" / "attack_subset.csv")
    assert roundtrip_rate(subset["text"].tolist()) >= 0.99  # 498/500 at time of writing


def test_generate_candidates_dedupes_and_drops_original() -> None:
    texts = ["a good film .", "bad ."]
    df = generate_candidates(texts, stub_translator, ["fr", "de"])
    assert list(df.columns[:4]) == ["subset_idx", "pivot", "fwd_rank", "bwd_rank"]
    a = df[df["subset_idx"] == 0]
    # Only "fine"/"nice" variants are new; the unchanged back-translation equals the original.
    assert sorted(a["text"]) == ["a fine film .", "a nice film ."]
    assert (a["pivot"] == "fr").all() and (a["fwd_rank"] == 0).all()  # first occurrence kept
    assert (df["subset_idx"] == 1).sum() == 0  # nothing new for "bad ."
    assert a["raw_text"].iloc[0] == "A fine film."  # natural text kept for the audit


def test_build_cache_stats_and_hash() -> None:
    subset = pd.DataFrame({"test_idx": [0, 1], "text": ["a good film .", "bad ."], "label": [1, 0]})
    cands, stats = build_cache(
        subset, stub_translator, BT, lambda a, b: np.linspace(0.7, 0.9, len(b))
    )
    assert stats["n_candidates"] == len(cands) == 2
    assert stats["n_examples_without_candidate"] == 1
    assert stats["n_examples_with_candidate_above_tau"] == 1
    assert stats["roundtrip_rate"] == 1.0
    h = candidates_sha256(cands)
    assert h == candidates_sha256(cands.copy())
    assert h != candidates_sha256(cands.assign(similarity=cands["similarity"] + 1e-9))


def test_load_candidates_checks_subset(tmp_path: Path) -> None:
    subset = pd.DataFrame({"test_idx": [0], "text": ["a good film ."], "label": [1]})
    with pytest.raises(FileNotFoundError, match="src.backtranslation"):
        load_candidates("sst2", tmp_path, subset)
    path, manifest = cache_paths("sst2", tmp_path)
    path.parent.mkdir(parents=True)
    cands, _ = build_cache(subset, stub_translator, BT, lambda a, b: np.ones(len(b)))
    cands.to_parquet(path, index=False)
    manifest.write_text(json.dumps({"attack_subset_sha256": fingerprint(subset)}))
    pd.testing.assert_frame_equal(load_candidates("sst2", tmp_path, subset), cands)
    with pytest.raises(RuntimeError, match="different attack subset"):
        load_candidates("sst2", tmp_path, subset.assign(label=[0]))
