"""Back-translation paraphrase candidates for the sentence-level attack.

Usage:
    python -m src.backtranslation --dataset sst2          # writes the candidate cache once

Design (``docs/backtranslation_attack.md``):

* Candidates are generated once per dataset, independently of any model, and cached in
  ``data/processed/<dataset>/backtranslation_candidates.parquet``. Every model and seed then
  faces exactly the same paraphrases (paired comparison), and the attack itself is only
  classification, cheap on CPU.
* SST-2 text is PTB-tokenized and lowercased; MarianMT was trained on natural text. Sentences
  are detokenized before translation and every candidate is re-tokenized afterwards with the
  same Treebank conventions, so a flip cannot come from formatting (``it's`` vs ``it 's``).
* The translator is injected (``Translator``), so tests use a stub instead of MarianMT.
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

import pandas as pd

from models.utils import (
    BacktranslationConfig,
    get_device,
    load_attack_config,
    resolve_path,
    save_json,
    set_seed,
)
from src.preprocessing import TEXT_COL, fingerprint, load_processed

CANDIDATES_FILE = "backtranslation_candidates.parquet"
MANIFEST_FILE = "backtranslation_candidates.json"
SOURCE_LANG = "en"
# (texts, source language, target language) -> per text, its hypotheses (best first)
Translator = Callable[[list[str], str, str], list[list[str]]]


# --------------------------------------------------------------------------- tokenization
def detokenize(text: str) -> str:
    """PTB-tokenized lowercase text -> natural English for the translator.

    Args:
        text: E.g. ``"it 's not bad , is it ?"``.

    Returns:
        E.g. ``"It's not bad, is it?"`` (first letter capitalised).
    """
    from nltk.tokenize.treebank import TreebankWordDetokenizer

    out = TreebankWordDetokenizer().detokenize(text.split())
    return out[:1].upper() + out[1:]


def retokenize(text: str) -> str:
    """Natural English -> the dataset's format (lowercase, Treebank tokens).

    Inverse of :func:`detokenize` on 498/500 SST-2 attack-subset sentences (the control is
    reported in the cache manifest).

    Args:
        text: Translator output.

    Returns:
        Space-joined lowercase Treebank tokens.
    """
    from nltk.tokenize.treebank import TreebankWordTokenizer

    return " ".join(TreebankWordTokenizer().tokenize(text.lower()))


def roundtrip_rate(texts: Sequence[str]) -> float:
    """Share of texts with ``retokenize(detokenize(x)) == x``.

    Any gap is formatting noise an attack would otherwise get credit for.

    Args:
        texts: Dataset texts.

    Returns:
        Fraction in [0, 1].
    """
    return sum(retokenize(detokenize(t)) == t for t in texts) / len(texts)


# --------------------------------------------------------------------------- generation
def generate_candidates(
    texts: Sequence[str], translator: Translator, pivots: Sequence[str]
) -> pd.DataFrame:
    """Back-translate every text through every pivot and keep distinct new candidates.

    Args:
        texts: Dataset-format texts (row ``i`` is subset index ``i``).
        translator: Batch translator.
        pivots: Pivot languages, in priority order.

    Returns:
        One row per distinct candidate: ``subset_idx, pivot, fwd_rank, bwd_rank, pivot_text,
        raw_text, text``. ``text`` is re-tokenized; duplicates (first kept, in pivot / rank
        order) and candidates equal to the original are removed.
    """
    natural = [detokenize(t) for t in texts]
    rows: list[dict[str, Any]] = []
    for pivot in pivots:
        forward = translator(natural, SOURCE_LANG, pivot)
        flat = [(i, r, hyp) for i, hyps in enumerate(forward) for r, hyp in enumerate(hyps)]
        backward = translator([hyp for _, _, hyp in flat], pivot, SOURCE_LANG)
        for (i, fwd_rank, pivot_text), hyps in zip(flat, backward, strict=True):
            for bwd_rank, raw in enumerate(hyps):
                rows.append(
                    {
                        "subset_idx": i,
                        "pivot": pivot,
                        "fwd_rank": fwd_rank,
                        "bwd_rank": bwd_rank,
                        "pivot_text": pivot_text,
                        "raw_text": raw,
                        "text": retokenize(raw),
                    }
                )
    df = pd.DataFrame(
        rows,
        columns=["subset_idx", "pivot", "fwd_rank", "bwd_rank", "pivot_text", "raw_text", "text"],
    )
    original = pd.Series(list(texts))[df["subset_idx"]].to_numpy()
    df = df[df["text"] != original]
    df = df.drop_duplicates(["subset_idx", "text"], keep="first")
    return df.sort_values("subset_idx", kind="stable").reset_index(drop=True)


class MarianTranslator:
    """MarianMT beam-search translator (Helsinki-NLP opus-mt), one model per direction."""

    def __init__(self, cfg: BacktranslationConfig, device: str | None = None) -> None:
        """Set up; models load lazily, on first use of each direction.

        Args:
            cfg: Back-translation settings (model templates, beams, batch size).
            device: Torch device name (default: best available).
        """
        self.cfg = cfg
        self.device = get_device(device)
        self._models: dict[tuple[str, str], tuple[Any, Any]] = {}
        self.revisions: dict[str, str] = {}

    def model_name(self, src: str, tgt: str) -> str:
        """Hub name of the model for one direction.

        Args:
            src: Source language.
            tgt: Target language.

        Returns:
            E.g. ``Helsinki-NLP/opus-mt-en-fr``.
        """
        if src == SOURCE_LANG:
            return self.cfg.forward_model.format(pivot=tgt)
        return self.cfg.backward_model.format(pivot=src)

    def _load(self, src: str, tgt: str) -> tuple[Any, Any]:
        """Load (and keep) the tokenizer and model of one direction."""
        if (src, tgt) not in self._models:
            from transformers import MarianMTModel, MarianTokenizer

            name = self.model_name(src, tgt)
            tok = MarianTokenizer.from_pretrained(name)
            model = MarianMTModel.from_pretrained(name).to(self.device).eval()
            self.revisions[name] = getattr(model.config, "_commit_hash", None) or "unknown"
            self._models[(src, tgt)] = (tok, model)
        return self._models[(src, tgt)]

    def __call__(self, texts: list[str], src: str, tgt: str) -> list[list[str]]:
        """Translate a batch; see :data:`Translator`."""
        import torch

        tok, model = self._load(src, tgt)
        k = self.cfg.num_return_sequences
        out: list[list[str]] = []
        for start in range(0, len(texts), self.cfg.batch_size):
            batch = texts[start : start + self.cfg.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    num_beams=self.cfg.num_beams,
                    num_return_sequences=k,
                    max_new_tokens=self.cfg.max_new_tokens,
                    do_sample=False,
                )
            dec = tok.batch_decode(gen, skip_special_tokens=True)
            out.extend(dec[j * k : (j + 1) * k] for j in range(len(batch)))
            print(f"  {src}->{tgt}: {min(start + len(batch), len(texts))}/{len(texts)}", end="\r")
        print()
        return out


# --------------------------------------------------------------------------- cache
def candidates_sha256(cands: pd.DataFrame) -> str:
    """Content hash of a candidate pool (what an attack run depends on).

    Args:
        cands: Candidates with ``subset_idx``, ``text`` and ``similarity``.

    Returns:
        Hex digest over rows in order (similarity as its exact float repr).
    """
    h = hashlib.sha256()
    for i, text, sim in zip(cands["subset_idx"], cands["text"], cands["similarity"], strict=True):
        h.update(f"{int(i)}\t{text}\t{float(sim)!r}\n".encode())
    return h.hexdigest()


def cache_paths(dataset: str, processed_dir: str | Path) -> tuple[Path, Path]:
    """Where a dataset's candidate cache and its manifest live.

    Args:
        dataset: Dataset name.
        processed_dir: Root of processed data.

    Returns:
        ``(parquet path, manifest path)``.
    """
    root = resolve_path(processed_dir) / dataset
    return root / CANDIDATES_FILE, root / MANIFEST_FILE


def load_candidates(dataset: str, processed_dir: str | Path, subset: pd.DataFrame) -> pd.DataFrame:
    """Load the candidate cache and check it was built from this attack subset.

    Args:
        dataset: Dataset name.
        processed_dir: Root of processed data.
        subset: The attack subset the attack runs on.

    Returns:
        The candidates (with ``similarity``).

    Raises:
        FileNotFoundError: If the cache was not generated yet.
        RuntimeError: If it was built from a different subset.
    """
    path, manifest = cache_paths(dataset, processed_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python -m src.backtranslation first")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta["attack_subset_sha256"] != fingerprint(subset):
        raise RuntimeError(f"{path} was built from a different attack subset; regenerate it")
    return pd.read_parquet(path)


def build_cache(
    subset: pd.DataFrame,
    translator: Translator,
    cfg: BacktranslationConfig,
    similarity_fn: Callable[[Sequence[str], Sequence[str]], Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate candidates, score their similarity to the original, summarise.

    Args:
        subset: Attack subset.
        translator: Batch translator.
        cfg: Back-translation settings.
        similarity_fn: ``(originals, candidates) -> cosine`` (the reporting metric).

    Returns:
        ``(candidates, stats)``.
    """
    texts = subset[TEXT_COL].tolist()
    t0 = time.time()
    cands = generate_candidates(texts, translator, cfg.pivots)
    originals = [texts[i] for i in cands["subset_idx"]]
    cands["similarity"] = similarity_fn(originals, cands["text"].tolist()) if len(cands) else []
    per_example = cands.groupby("subset_idx").size().reindex(range(len(texts)), fill_value=0)
    stats = {
        "n_examples": len(texts),
        "n_candidates": len(cands),
        "candidates_per_example_mean": float(per_example.mean()),
        "n_examples_without_candidate": int((per_example == 0).sum()),
        "n_examples_with_candidate_above_tau": int(
            cands.loc[cands["similarity"] >= cfg.tau, "subset_idx"].nunique()
        ),
        "similarity_quantiles": {
            str(q): float(cands["similarity"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        }
        if len(cands)
        else {},
        "roundtrip_rate": roundtrip_rate(texts),
        "generation_s": time.time() - t0,
    }
    return cands, stats


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: generate and cache the candidates of one dataset.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Raises:
        FileExistsError: If the cache exists (pass ``--force`` to regenerate).
    """
    from src.evaluation import cosine_similarity_pairs

    parser = argparse.ArgumentParser(description="Generate back-translation candidates.")
    parser.add_argument("--dataset", default="sst2")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--attack-config", default="configs/attacks.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0, help="beam search is deterministic")
    parser.add_argument("--force", action="store_true", help="overwrite an existing cache")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    suite = load_attack_config(resolve_path(args.attack_config))
    cfg = suite.backtranslation
    if cfg is None:
        raise ValueError(f"{args.attack_config} has no backtranslation section")
    path, manifest = cache_paths(args.dataset, args.processed_dir)
    if path.exists() and not args.force:
        raise FileExistsError(f"{path} exists (attack runs pin its hash); --force to rebuild")
    subset = load_processed(args.dataset, args.processed_dir)["attack_subset"]
    translator = MarianTranslator(cfg, args.device)
    cands, stats = build_cache(
        subset,
        translator,
        cfg,
        lambda a, b: cosine_similarity_pairs(
            a, b, suite.similarity.model_name, suite.similarity.batch_size
        ),
    )
    cands.to_parquet(path, index=False)
    save_json(
        {
            "dataset": args.dataset,
            "attack_subset_sha256": fingerprint(subset),
            "candidates_sha256": candidates_sha256(cands),
            "config": dataclasses.asdict(cfg),
            "similarity_model": suite.similarity.model_name,
            "translation_models": translator.revisions,
            "transformers_version": version("transformers"),
            "device": str(translator.device),
            "stats": stats,
        },
        manifest,
        overwrite=args.force,
    )
    print(f"{len(cands)} candidates -> {path}")
    print(stats)


if __name__ == "__main__":
    main()
