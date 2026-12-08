"""TextAttack recipes on the fixed attack subset, resumable and time-limited.

Usage:
    python -m src.attacks --config configs/bilstm_sst2.yaml                 # every seed/attack
    python -m src.attacks --config configs/tfidf_logreg_sst2.yaml --attacks pwws --seeds 42

One run = (model experiment, attack, training seed). It attacks the trained checkpoint
``checkpoints/<experiment>/<seed>`` on ``data/processed/<dataset>/attack_subset.csv``, with the
query budget and recipes of ``configs/attacks.yaml``, and writes
``results/attacks/<experiment>/<attack>/<seed>/{examples.csv,metrics.json,run.json}``.

Design:

* Our own loop over ``Attack.attack(text, label)`` instead of ``textattack.Attacker``: each
  finished example is appended to ``examples.partial.jsonl`` at once, so a time limit or a
  disconnect loses at most the example in progress, and a re-run resumes where it stopped.
  (TextAttack's own checkpoints pickle the whole attack, which is fragile across versions.)
* Each example is attacked with its own seed derived from (training seed, subset index), after
  clearing TextAttack's caches. An example's result therefore does not depend on which examples
  ran before it, so a resumed run is identical to an uninterrupted one. This matters for
  DeepWordBug, whose character edits are random; TextFooler and PWWS are deterministic.
* ``run.json`` pins what the run means (model checkpoint hash, subset hash, recipe, budget).
  Resuming with anything different is an error, never a silent mix.
* Examples the model already gets wrong are TextAttack ``SkippedAttackResult``s: recorded with
  ``result=skipped`` and counted separately (see ``src.evaluation.attack_metrics``).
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
    ExperimentConfig,
    RecipeConfig,
    hardware_info,
    load_attack_config,
    load_config,
    resolve_path,
    save_json,
    set_seed,
)
from src.evaluation import (
    FAILED,
    SKIPPED,
    SUCCESS,
    attack_metrics,
    cosine_similarity_pairs,
)
from src.inference import TextClassifier, load_classifier
from src.preprocessing import DATASET_SPECS, LABEL_COL, TEXT_COL, fingerprint, load_processed

PARTIAL_FILE = "examples.partial.jsonl"
RESULT_NAMES = {
    "SuccessfulAttackResult": SUCCESS,
    "FailedAttackResult": FAILED,
    "SkippedAttackResult": SKIPPED,
}
SimilarityFn = Callable[[Sequence[str], Sequence[str]], np.ndarray]
# TextFooler's part-of-speech constraint calls nltk.pos_tag, which since NLTK 3.9 loads the
# "_eng" tagger; TextAttack 0.3.11 only downloads the old pickle-based one. Same model, so the
# baselines (run with it installed) stay comparable.
NLTK_RESOURCES = (
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("taggers/universal_tagset", "universal_tagset"),  # TextFooler maps tags to this tagset
)


# --------------------------------------------------------------------------- building blocks
def build_attack(classifier: TextClassifier, recipe: RecipeConfig, suite: AttackSuiteConfig) -> Any:
    """Build a TextAttack recipe around a classifier, with the shared query budget.

    Args:
        classifier: Trained classifier.
        recipe: Which recipe.
        suite: Shared attack settings (query budget, model batch size).

    Returns:
        A ``textattack.Attack``.
    """
    from textattack import attack_recipes

    from src.wrappers import build_model_wrapper

    attack = getattr(attack_recipes, recipe.textattack_recipe).build(
        build_model_wrapper(classifier)
    )
    attack.goal_function.query_budget = suite.query_budget  # what AttackArgs.query_budget does
    attack.goal_function.batch_size = suite.model_batch_size
    return attack


def example_seed(seed: int, subset_idx: int) -> int:
    """Per-example RNG seed, independent of the order examples are attacked in.

    Args:
        seed: Training seed of the attacked model.
        subset_idx: Position of the example in the attack subset.

    Returns:
        A 32-bit seed (``SeedSequence`` mixing avoids collisions such as (42, 1) vs (43, 0)).
    """
    return int(np.random.SeedSequence([seed, subset_idx]).generate_state(1)[0])


def checkpoint_sha256(directory: str | Path) -> str:
    """Hash every file of a checkpoint, to tie attack results to the exact attacked model.

    Args:
        directory: Checkpoint directory.

    Returns:
        Hex digest over sorted relative paths and file bytes.
    """
    directory = Path(directory)
    h = hashlib.sha256()
    for f in sorted(p for p in directory.rglob("*") if p.is_file()):
        h.update(f.relative_to(directory).as_posix().encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def result_record(
    result: Any, subset_idx: int, test_idx: int, query_budget: int, time_s: float
) -> dict[str, Any]:
    """Flatten one TextAttack ``AttackResult`` into a CSV row.

    Args:
        result: The attack result.
        subset_idx: Position in the attack subset.
        test_idx: Row of the example in the test split.
        query_budget: Budget the attack ran with.
        time_s: Seconds spent on this example.

    Returns:
        Row with texts, labels, probabilities, changed words, queries and timing. The
        "perturbed" fields hold the adversarial text for successful attacks and the last
        attempt for failed ones; they are empty for skipped examples.
    """
    kind = RESULT_NAMES.get(type(result).__name__)
    if kind is None:
        raise ValueError(f"Unexpected TextAttack result {type(result).__name__}")
    orig, pert = result.original_result, result.perturbed_result
    o_text, p_text = orig.attacked_text, pert.attacked_text
    o_probs = np.asarray(orig.raw_output, dtype=float).ravel()
    p_probs = np.asarray(pert.raw_output, dtype=float).ravel()
    label = int(orig.ground_truth_output)
    changed = sorted(o_text.all_words_diff(p_text)) if kind != SKIPPED else []
    words = o_text.words
    queries = int(pert.num_queries)
    rec: dict[str, Any] = {
        "subset_idx": subset_idx,
        "test_idx": test_idx,
        "result": kind,
        "label": label,
        "orig_pred": int(o_probs.argmax()),
        "orig_conf": float(o_probs.max()),
        "orig_label_prob": float(o_probs[label]),
        "original_text": o_text.text,
        "perturbed_text": "" if kind == SKIPPED else p_text.text,
        "pert_pred": None if kind == SKIPPED else int(p_probs.argmax()),
        "pert_conf": None if kind == SKIPPED else float(p_probs.max()),
        "pert_label_prob": None if kind == SKIPPED else float(p_probs[label]),
        "words_changed": "; ".join(f"{words[i]} -> {p_text.words[i]}" for i in changed),
        "n_words_changed": len(changed),
        "n_words": len(words),
        "pct_words_perturbed": 100.0 * len(changed) / len(words) if words else 0.0,
        "num_queries": queries,
        "budget_exhausted": kind == FAILED and queries >= query_budget,
        "time_s": time_s,
    }
    return rec


def _word_diff(a: list[str], b: list[str]) -> tuple[int, str]:
    """Word-level edit distance and a readable list of the edits.

    Paraphrases change length and word order, so TextAttack's position-wise word diff does not
    apply; Levenshtein distance over words counts insertions, deletions and substitutions.

    Args:
        a: Original words.
        b: Paraphrase words.

    Returns:
        ``(edit distance, "old -> new; ...")`` (``∅`` marks an insertion or deletion).
    """
    import difflib

    from nltk.metrics.distance import edit_distance

    ops = difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
    edits = [
        f"{' '.join(a[i1:i2]) or '∅'} -> {' '.join(b[j1:j2]) or '∅'}"
        for tag, i1, i2, j1, j2 in ops
        if tag != "equal"
    ]
    return edit_distance(a, b), "; ".join(edits)


def backtranslation_record(
    classifier: TextClassifier,
    text: str,
    label: int,
    candidates: pd.DataFrame,
    tau: float,
    subset_idx: int,
    test_idx: int,
    query_budget: int,
) -> dict[str, Any]:
    """Attack one example with its cached paraphrases (decision-based, at most one pass).

    The attacker may only use candidates with similarity >= ``tau``. It succeeds if one of them
    is misclassified, and reports the most similar such candidate. Every candidate is also
    classified (not counted as queries) to record ``max_flip_similarity``, the similarity of
    the most similar misclassified candidate at any threshold: the run's ASR-vs-tau curve.

    Args:
        classifier: Attacked model.
        text: Original text (dataset format).
        label: Gold label.
        candidates: This example's candidates (``text``, ``similarity``, ``pivot``).
        tau: Similarity threshold.
        subset_idx: Position in the attack subset.
        test_idx: Row in the test split.
        query_budget: Shared budget (never binding: at most 1 + #candidates queries).

    Returns:
        A record with the same columns as :func:`result_record`, plus ``n_candidates``,
        ``n_kept``, ``max_flip_similarity`` and ``pivot``.
    """
    probs = classifier.predict_proba([text, *candidates["text"].tolist()])
    o_probs, c_probs = probs[0], probs[1:]
    sims = candidates["similarity"].to_numpy(dtype=float)
    flip = c_probs.argmax(axis=1) != label
    kept = sims >= tau
    words = text.split()
    rec: dict[str, Any] = {
        "subset_idx": subset_idx,
        "test_idx": test_idx,
        "label": label,
        "orig_pred": int(o_probs.argmax()),
        "orig_conf": float(o_probs.max()),
        "orig_label_prob": float(o_probs[label]),
        "original_text": text,
        "n_words": len(words),
        "n_candidates": len(candidates),
        "n_kept": int(kept.sum()),
        "max_flip_similarity": float(sims[flip].max()) if flip.any() else float("nan"),
    }
    if o_probs.argmax() != label:  # already wrong: not attacked, as in TextAttack
        return rec | {
            "result": SKIPPED,
            "perturbed_text": "",
            "pert_pred": None,
            "pert_conf": None,
            "pert_label_prob": None,
            "words_changed": "",
            "n_words_changed": 0,
            "pct_words_perturbed": 0.0,
            "num_queries": 1,
            "budget_exhausted": False,
            "pivot": "",
            "max_flip_similarity": float("nan"),
        }
    if (flip & kept).any():
        kind = SUCCESS
        j = int(np.flatnonzero(flip & kept)[np.argmax(sims[flip & kept])])
    else:
        kind = FAILED
        # best attempt: the usable candidate closest to flipping (None: nothing usable)
        j = int(np.flatnonzero(kept)[np.argmin(c_probs[kept, label])]) if kept.any() else None
    p_text = text if j is None else str(candidates["text"].iloc[j])
    p_probs = o_probs if j is None else c_probs[j]
    n_changed, changes = _word_diff(words, p_text.split())
    queries = 1 + int(kept.sum())
    return rec | {
        "result": kind,
        "perturbed_text": p_text,
        "pert_pred": int(p_probs.argmax()),
        "pert_conf": float(p_probs.max()),
        "pert_label_prob": float(p_probs[label]),
        "words_changed": changes,
        "n_words_changed": n_changed,
        "pct_words_perturbed": 100.0 * n_changed / len(words) if words else 0.0,
        "num_queries": queries,
        "budget_exhausted": kind == FAILED and queries >= query_budget,
        "pivot": "" if j is None else str(candidates["pivot"].iloc[j]),
    }


def tau_curve(records: pd.DataFrame, taus: Sequence[float]) -> list[dict[str, float]]:
    """ASR and accuracy under attack as a function of the similarity threshold.

    Args:
        records: Back-translation records (``result``, ``max_flip_similarity``).
        taus: Thresholds.

    Returns:
        One ``{"tau", "attack_success_rate", "accuracy_under_attack"}`` per threshold.
    """
    attacked = (records["result"] != SKIPPED).to_numpy()
    best = records["max_flip_similarity"].to_numpy(dtype=float)
    out = []
    for t in taus:
        succ = attacked & (best >= t)  # NaN >= t is False
        out.append(
            {
                "tau": float(t),
                "attack_success_rate": float(succ.sum() / attacked.sum()) if attacked.any() else 0,
                "accuracy_under_attack": float((attacked & ~succ).sum() / len(records)),
            }
        )
    return out


def clean_check(
    probs: np.ndarray, labels: np.ndarray, attacked: np.ndarray, tie_tolerance: float
) -> dict[str, Any]:
    """Check that TextAttack attacked exactly the examples our classifier gets right.

    The attacked wrapper must be the evaluated model. Disagreements are tolerated only on
    numerical near-ties (GPU batching/padding differs between the two code paths).

    Args:
        probs: ``[n, k]`` probabilities from the classifier's own inference path.
        labels: Gold labels.
        attacked: Whether TextAttack attacked each example (i.e. found it correct).
        tie_tolerance: Max top-2 margin for a tolerated disagreement.

    Returns:
        ``{"direct_accuracy", "n_disagreements"}``.

    Raises:
        RuntimeError: On a disagreement that is not a near-tie.
    """
    correct = probs.argmax(axis=1) == labels
    top2 = np.sort(probs, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    disagree = correct != attacked
    bad = np.flatnonzero(disagree & (margin >= tie_tolerance))
    if len(bad):
        raise RuntimeError(
            f"TextAttack and the classifier disagree on {len(bad)} clear-cut examples "
            f"(subset rows {bad[:10].tolist()}): the wrapper is not the evaluated model"
        )
    return {"direct_accuracy": float(correct.mean()), "n_disagreements": int(disagree.sum())}


def _read_partial(path: Path) -> list[dict[str, Any]]:
    """Read finished examples, ignoring a trailing line cut by a crash mid-write.

    Args:
        path: ``examples.partial.jsonl``.

    Returns:
        Records, in file order.
    """
    if not path.exists():
        return []
    out = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return out


def _check_or_write_run_info(path: Path, run_info: dict[str, Any]) -> None:
    """Pin a run's definition on first start; refuse to resume a differently defined run.

    Args:
        path: ``run.json``.
        run_info: What defines this run.

    Raises:
        RuntimeError: If an existing ``run.json`` differs.
    """
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != run_info:
            diff = sorted(k for k in set(old) | set(run_info) if old.get(k) != run_info.get(k))
            raise RuntimeError(f"{path.parent} was started with different {diff}; archive it")
    else:
        save_json(run_info, path)


# --------------------------------------------------------------------------- one run
def run_attack(
    classifier: TextClassifier,
    subset: pd.DataFrame,
    recipe: RecipeConfig,
    suite: AttackSuiteConfig,
    seed: int,
    out_dir: Path,
    run_info: dict[str, Any],
    similarity_fn: SimilarityFn | None = None,
    max_new: int | None = None,
    attack: Any = None,
    candidates: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Attack every subset example once (resumable); finalize metrics when all are done.

    Args:
        classifier: The attacked model.
        subset: Attack subset (``test_idx``, ``text``, ``label``).
        recipe: Which recipe.
        suite: Shared settings (budget, time limit).
        seed: Training seed of the model (also seeds the attack, per example).
        out_dir: ``results/attacks/<model>/<attack>/<seed>``.
        run_info: Run definition pinned in ``run.json``.
        similarity_fn: ``(originals, adversarials) -> cosine``; default sentence-transformers.
        max_new: Attack at most this many new examples in this call (smoke tests).
        attack: Pre-built TextAttack attack (tests); default built from ``recipe``.
        candidates: Paraphrase pool, required by the back-translation recipe.

    Returns:
        The final metrics dict, or ``None`` if the run stopped early (time limit / ``max_new``)
        and must be resumed.

    Raises:
        RuntimeError: If existing results or a partial run were produced by a different run
            definition.
    """
    if (out_dir / "metrics.json").exists():
        done = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        if done["run"] != run_info:
            raise RuntimeError(f"{out_dir} holds results of a different run; archive it")
        print(f"[{out_dir}] already finished: skip")
        return done
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_or_write_run_info(out_dir / "run.json", run_info)

    partial = out_dir / PARTIAL_FILE
    records = _read_partial(partial)
    done_idx = {r["subset_idx"] for r in records}
    todo = [i for i in range(len(subset)) if i not in done_idx]
    if todo:
        print(f"[{out_dir}] {len(done_idx)} done, {len(todo)} to attack")
        attack_one = _example_attacker(classifier, recipe, suite, seed, attack, candidates)
        t_start = time.time()
        with open(partial, "a", encoding="utf-8") as fh:
            for n_new, i in enumerate(todo):
                if time.time() - t_start > suite.time_limit_s or (
                    max_new is not None and n_new >= max_new
                ):
                    print(f"[{out_dir}] stopped after {n_new} new examples; re-run to resume")
                    return None
                t0 = time.time()
                rec = attack_one(i, subset.iloc[i])
                rec["time_s"] = time.time() - t0
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                records.append(rec)
    return _finalize(classifier, subset, records, suite, out_dir, run_info, similarity_fn)


def _example_attacker(
    classifier: TextClassifier,
    recipe: RecipeConfig,
    suite: AttackSuiteConfig,
    seed: int,
    attack: Any,
    candidates: pd.DataFrame | None,
) -> Callable[[int, pd.Series], dict[str, Any]]:
    """The per-example step of a run: a TextAttack recipe or the back-translation attack.

    Args:
        classifier: Attacked model.
        recipe: Recipe (``textattack_recipe`` None means back-translation).
        suite: Shared settings.
        seed: Training seed (seeds TextAttack per example).
        attack: Pre-built TextAttack attack, or None.
        candidates: Paraphrase pool (back-translation only).

    Returns:
        ``(subset_idx, row) -> record`` (without ``time_s``).

    Raises:
        ValueError: If back-translation is asked for without candidates or settings.
    """
    if recipe.textattack_recipe is None:
        if candidates is None or suite.backtranslation is None:
            raise ValueError(f"{recipe.name} needs the candidate pool and its settings")
        tau = suite.backtranslation.tau
        groups = {i: g for i, g in candidates.groupby("subset_idx", sort=False)}
        empty = candidates.iloc[:0]

        def attack_bt(i: int, row: pd.Series) -> dict[str, Any]:
            return backtranslation_record(
                classifier,
                str(row[TEXT_COL]),
                int(row[LABEL_COL]),
                groups.get(i, empty),
                tau,
                i,
                int(row["test_idx"]),
                suite.query_budget,
            )

        return attack_bt

    attack = attack or build_attack(classifier, recipe, suite)

    def attack_textattack(i: int, row: pd.Series) -> dict[str, Any]:
        set_seed(example_seed(seed, i))
        attack.clear_cache()  # no cross-example state: resumed == uninterrupted
        result = attack.attack(str(row[TEXT_COL]), int(row[LABEL_COL]))
        return result_record(result, i, int(row["test_idx"]), suite.query_budget, 0.0)

    return attack_textattack


def _finalize(
    classifier: TextClassifier,
    subset: pd.DataFrame,
    records: list[dict[str, Any]],
    suite: AttackSuiteConfig,
    out_dir: Path,
    run_info: dict[str, Any],
    similarity_fn: SimilarityFn | None,
) -> dict[str, Any]:
    """Add similarities, compute metrics, write ``examples.csv`` + ``metrics.json``.

    Args:
        classifier: The attacked model (for the clean-accuracy cross-check).
        subset: Attack subset.
        records: One record per subset example.
        suite: Shared settings.
        out_dir: Run directory.
        run_info: Run definition.
        similarity_fn: Similarity function (default sentence-transformers).

    Returns:
        The metrics dict.

    Raises:
        RuntimeError: Via :func:`clean_check`.
    """
    df = pd.DataFrame(records).sort_values("subset_idx", kind="stable").reset_index(drop=True)
    if list(df["subset_idx"]) != list(range(len(subset))):
        raise RuntimeError(f"{out_dir}: records do not cover the subset exactly once")
    sim_fn = similarity_fn or (
        lambda a, b: cosine_similarity_pairs(
            a, b, suite.similarity.model_name, suite.similarity.batch_size
        )
    )
    succ = df["result"] == SUCCESS
    df["similarity"] = np.nan
    df.loc[succ, "similarity"] = sim_fn(
        df.loc[succ, "original_text"].tolist(), df.loc[succ, "perturbed_text"].tolist()
    )
    metrics = attack_metrics(df)
    if "max_flip_similarity" in df and suite.backtranslation is not None:  # back-translation
        metrics["n_no_candidate"] = int(((df["result"] == FAILED) & (df["n_kept"] == 0)).sum())
        metrics["candidates_per_example_mean"] = float(df["n_candidates"].mean())
        metrics["tau_curve"] = tau_curve(df, suite.backtranslation.tau_grid)
    metrics["clean_check"] = clean_check(
        classifier.predict_proba(subset[TEXT_COL].tolist()),
        subset[LABEL_COL].to_numpy(),
        (df["result"] != SKIPPED).to_numpy(),
        suite.tie_tolerance,
    )
    out = {
        "model": run_info["model"],
        "attack": run_info["attack"],
        "seed": run_info["seed"],
        "metrics": metrics,
        "run": run_info,
        "timing": {
            "attack_s": float(df["time_s"].sum()),
            "mean_s_per_example": float(df["time_s"].mean()),
        },
        "hardware": hardware_info(),
    }
    examples = out_dir / "examples.csv"
    if examples.exists():
        raise FileExistsError(f"Refusing to overwrite {examples}")
    df.to_csv(examples, index=False)
    save_json(out, out_dir / "metrics.json")
    (out_dir / PARTIAL_FILE).unlink()  # superseded by examples.csv
    m = metrics
    print(
        f"[{out_dir}] clean {m['clean_accuracy']:.3f} | under attack "
        f"{m['accuracy_under_attack']:.3f} | ASR {m['attack_success_rate']:.3f}"
    )
    return out


# --------------------------------------------------------------------------- CLI
def make_run_info(
    experiment: str,
    recipe: RecipeConfig,
    suite: AttackSuiteConfig,
    seed: int,
    ckpt_dir: Path,
    subset: pd.DataFrame,
    candidates: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Everything that defines a run's results (and nothing that only affects speed).

    Args:
        experiment: Model experiment name.
        recipe: Recipe.
        suite: Shared settings.
        seed: Training seed.
        ckpt_dir: Attacked checkpoint.
        subset: Attack subset.
        candidates: Back-translation pool (its hash and tau then define the run too).

    Returns:
        JSON-serialisable run definition.
    """
    info = {
        "model": experiment,
        "attack": recipe.name,
        "seed": seed,
        "recipe": dataclasses.asdict(recipe),
        "query_budget": suite.query_budget,
        "similarity_model": suite.similarity.model_name,
        "checkpoint_sha256": checkpoint_sha256(ckpt_dir),  # not the path: Colab != local
        "attack_subset_sha256": fingerprint(subset),
        "textattack_version": version("textattack"),
    }
    if recipe.textattack_recipe is None:
        from src.backtranslation import candidates_sha256

        if candidates is None or suite.backtranslation is None:
            raise ValueError(f"{recipe.name} needs the candidate pool and its settings")
        info["candidates_sha256"] = candidates_sha256(candidates)
        info["tau"] = suite.backtranslation.tau
    return info


def run_plan(
    configs: Sequence[ExperimentConfig],
    seeds: Sequence[int] | None,
    attacks: Sequence[str] | None,
) -> list[tuple[int, ExperimentConfig, str]]:
    """Order runs seed-major: every model x attack for the first seed, then the next seed.

    A partial run then still covers every model x attack (one seed each) instead of a few
    models with all seeds.

    Args:
        configs: Model experiment configs.
        seeds: Seeds to run (default: the configs' seeds, which must agree).
        attacks: Recipe names (default: each config's ``attack.recipes``).

    Returns:
        ``(seed, config, attack)`` triples in run order.

    Raises:
        ValueError: If no seeds are given and the configs disagree on them.
    """
    if seeds is None:
        all_seeds = {tuple(c.seeds) for c in configs}
        if len(all_seeds) != 1:
            raise ValueError(f"Configs disagree on seeds {all_seeds}; pass --seeds")
        seeds = list(all_seeds.pop())
    return [
        (seed, cfg, name)
        for seed in seeds
        for cfg in configs
        for name in (attacks or cfg.attack.recipes)
    ]


def ensure_nltk_resources(resources: Sequence[tuple[str, str]] = NLTK_RESOURCES) -> list[str]:
    """Download the NLTK data the recipes need but TextAttack's own setup does not fetch.

    Fails loudly before any attack starts rather than on a recipe's first example.

    Args:
        resources: ``(nltk.data path, downloader package)`` pairs.

    Returns:
        The packages that were downloaded (empty if all were present).

    Raises:
        RuntimeError: If a download fails (e.g. no internet).
    """
    import nltk

    fetched = []
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            if not nltk.download(package, quiet=True):
                raise RuntimeError(f"Could not download NLTK resource {package!r}") from None
            fetched.append(package)
    return fetched


def keep_tensorflow_on_cpu() -> None:
    """Hide GPUs from TensorFlow (used only by TextFooler's Universal Sentence Encoder).

    Must run before TensorFlow touches a GPU. Reasons: (1) a pip-installed TensorFlow next to
    the platform's CUDA build of torch can find a cuDNN it was not built for and abort the whole
    process at its first GPU op, which no ``except`` catches; (2) the baselines' USE ran on CPU,
    so CPU keeps TextFooler's similarity constraint numerically identical across models;
    (3) USE is small: the attacked model, on torch, keeps the GPU.
    """
    try:
        import tensorflow as tf
    except ImportError:  # recipes without USE do not need TensorFlow
        return
    tf.config.set_visible_devices([], "GPU")


def run_all(
    plan: Sequence[tuple[int, ExperimentConfig, str]],
    run_one: Callable[[int, ExperimentConfig, str], Any],
) -> list[str]:
    """Run every planned run; a failing run is reported and the plan moves on.

    A crash in one recipe (e.g. a download error) must not cost the other model x attack runs.
    The failed run's ``examples.partial.jsonl`` stays, so the next invocation resumes it.

    Args:
        plan: ``(seed, config, attack)`` triples, from :func:`run_plan`.
        run_one: Executes one run.

    Returns:
        Names (``experiment/attack/seed``) of the runs that raised.
    """
    import traceback

    failed = []
    for k, (seed, cfg, name) in enumerate(plan, 1):
        print(f"=== run {k}/{len(plan)}: {cfg.experiment_name} {name} seed {seed}", flush=True)
        try:
            run_one(seed, cfg, name)
        except Exception:  # noqa: BLE001 - reported below and in the exit code
            traceback.print_exc()
            failed.append(f"{cfg.experiment_name}/{name}/{seed}")
            print(f"=== FAILED: {failed[-1]}", flush=True)
    return failed


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Raises:
        SystemExit: Exit code 1 if any run failed (after all the others ran).
    """
    parser = argparse.ArgumentParser(description="Attack trained models on the attack subset.")
    parser.add_argument("--config", nargs="+", required=True, help="model experiment config(s)")
    parser.add_argument("--attack-config", default="configs/attacks.yaml")
    parser.add_argument("--attacks", nargs="+", default=None, help="default: config's recipes")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="default: all")
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--max-new", type=int, default=None, help="smoke test: N new examples")
    args = parser.parse_args(argv)

    configs = [load_config(resolve_path(c)) for c in args.config]
    suite = load_attack_config(resolve_path(args.attack_config))
    plan = run_plan(configs, args.seeds, args.attacks)
    for _, _cfg, name in plan:
        suite.recipe(name)  # fail before any work on an unknown recipe
    keep_tensorflow_on_cpu()
    if fetched := ensure_nltk_resources():
        print("downloaded NLTK resources:", fetched, flush=True)
    loaded: tuple[str, int] | None = None
    classifier: TextClassifier | None = None

    def run_one(seed: int, cfg: ExperimentConfig, name: str) -> None:
        nonlocal loaded, classifier
        subset = load_processed(cfg.data.dataset, cfg.data.processed_dir)["attack_subset"]
        labels = set(range(len(DATASET_SPECS[cfg.data.dataset].label_names)))
        if not set(subset[LABEL_COL]) <= labels:
            raise ValueError(f"attack subset labels outside {labels}")
        ckpt_dir = resolve_path(args.checkpoint_root) / cfg.experiment_name / str(seed)
        if loaded != (cfg.experiment_name, seed):  # one model in memory at a time
            classifier, loaded = None, None  # a failed load must not leave a stale pairing
            set_seed(seed)
            classifier = load_classifier(ckpt_dir, device=args.device)
            loaded = (cfg.experiment_name, seed)
        assert classifier is not None
        recipe = suite.recipe(name)
        cands = None
        if recipe.textattack_recipe is None:
            from src.backtranslation import load_candidates

            cands = load_candidates(cfg.data.dataset, cfg.data.processed_dir, subset)
        out_dir = resolve_path(args.results_root) / "attacks" / cfg.experiment_name / name
        run_attack(
            classifier,
            subset,
            recipe,
            suite,
            seed,
            out_dir / str(seed),
            make_run_info(cfg.experiment_name, recipe, suite, seed, ckpt_dir, subset, cands),
            max_new=args.max_new,
            candidates=cands,
        )

    failed = run_all(plan, run_one)
    if failed:
        print(f"{len(failed)} run(s) failed, re-run to resume them: {failed}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
