"""Training: one entry point for every model type (clean, or with a Phase 4 defense).

Usage:
    python -m src.training --config configs/distilbert_sst2.yaml --seed 42
    python -m src.training --config configs/bilstm_sst2.yaml          # all seeds in config

For each (config, seed):
    checkpoints/<experiment>/<seed>/   best checkpoint (selected on validation)
    results/<experiment>/<seed>/       metrics.json, predictions_test.csv, classification_report.txt

Neural models are trained with one generic loop (AdamW, linear warmup/decay, gradient clipping,
optional fp16 on CUDA, length-bucketed batches), evaluated on validation ``evals_per_epoch``
times per epoch, and early-stopped on ``selection_metric``. The best checkpoint is re-loaded
from disk for the final evaluation, so the reported numbers are those of the saved artefact.

A config with a ``defense:`` section (Phase 4) trains the same model from scratch on the clean
train split plus the defense's generated examples (``src.defenses.apply_defense``); what was
added, and its hash, is logged under ``defense`` in ``metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from torch import nn
from transformers import get_linear_schedule_with_warmup

from models.advanced import build_hf_classifier
from models.baseline import BiLSTMClassifier, Vocab, build_tfidf_logreg
from models.utils import (
    ExperimentConfig,
    TrainingConfig,
    config_to_dict,
    count_parameters,
    dir_size_bytes,
    get_device,
    hardware_info,
    load_config,
    resolve_path,
    save_json,
    set_seed,
)
from src.evaluation import classification_metrics
from src.inference import (
    BiLSTMTextClassifier,
    HFTextClassifier,
    SklearnTextClassifier,
    TextClassifier,
    TorchTextClassifier,
    load_classifier,
)
from src.preprocessing import DATASET_SPECS, LABEL_COL, TEXT_COL, fingerprint, load_processed

NO_DECAY_KEYS: tuple[str, ...] = ("bias", "LayerNorm.weight", "layer_norm.weight")


# --------------------------------------------------------------------------- batching
def bucketed_batches(
    lengths: Sequence[int], batch_size: int, multiplier: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Shuffled mini-batches of indices, with length bucketing.

    The data is shuffled, cut into chunks of ``batch_size * multiplier``, each chunk is sorted
    by length and split into batches, and the batch order is shuffled again. Batches then hold
    similar-length texts (little padding: SST-2 averages 13 subwords but has outliers near 60)
    while keeping epoch-level randomness. ``multiplier <= 1`` gives plain shuffled batches.

    Args:
        lengths: Approximate length of each example.
        batch_size: Examples per batch.
        multiplier: Bucket size in batches.
        rng: Seeded generator (reproducible order per seed).

    Returns:
        List of index arrays.
    """
    lengths = np.asarray(lengths)
    perm = rng.permutation(len(lengths))
    chunk = batch_size * max(1, multiplier)
    batches: list[np.ndarray] = []
    for start in range(0, len(perm), chunk):
        idx = perm[start : start + chunk]
        if multiplier > 1:
            idx = idx[np.argsort(lengths[idx], kind="stable")]
        batches.extend(idx[i : i + batch_size] for i in range(0, len(idx), batch_size))
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def _param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """AdamW parameter groups: no weight decay on biases and LayerNorm weights (standard).

    Args:
        model: The model.
        weight_decay: Decay for the remaining parameters.

    Returns:
        Two parameter groups.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if any(k in name for k in NO_DECAY_KEYS) else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# --------------------------------------------------------------------------- neural loop
def train_neural(
    clf: TorchTextClassifier,
    train_texts: list[str],
    train_labels: np.ndarray,
    val_texts: list[str],
    val_labels: np.ndarray,
    tcfg: TrainingConfig,
    seed: int,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Generic early-stopped training loop for BiLSTM and HF classifiers.

    Args:
        clf: Classifier wrapping a freshly initialised model (on its device).
        train_texts: Training texts.
        train_labels: Training labels.
        val_texts: Validation texts.
        val_labels: Validation labels.
        tcfg: Training hyperparameters.
        seed: Seed for the batch-order generator.
        ckpt_dir: Where the best checkpoint is written (overwritten on improvement).

    Returns:
        Training summary: ``history``, ``best`` (step/epoch/val metric), step counts, timing.
    """
    model, device = clf.model, clf.device
    rng = np.random.default_rng(seed)
    approx_len = [len(t.split()) for t in train_texts]
    steps_per_epoch = math.ceil(len(train_texts) / tcfg.batch_size)
    total_steps = steps_per_epoch * tcfg.epochs
    eval_every = math.ceil(steps_per_epoch / tcfg.evals_per_epoch)

    optimizer = torch.optim.AdamW(_param_groups(model, tcfg.weight_decay), lr=tcfg.learning_rate)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(tcfg.warmup_ratio * total_steps), total_steps
    )
    use_amp = tcfg.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    labels_t = torch.as_tensor(train_labels, dtype=torch.long)

    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"value": -math.inf}
    bad_evals, step, stopped_early = 0, 0, False
    running, n_running = 0.0, 0
    t0 = time.time()
    model.train()

    for epoch in range(tcfg.epochs):
        batches = bucketed_batches(approx_len, tcfg.batch_size, tcfg.bucket_size_multiplier, rng)
        for i, idx in enumerate(batches):
            texts = [train_texts[j] for j in idx]
            y = labels_t[idx].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(clf._logits(texts).float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item()
            n_running += 1

            if (i + 1) % eval_every == 0 or i + 1 == len(batches):
                val = classification_metrics(val_labels, clf.predict(val_texts), clf.label_names)
                value = val[tcfg.selection_metric]
                record = {
                    "epoch": epoch + (i + 1) / len(batches),
                    "step": step,
                    "train_loss": running / n_running,
                    "val_accuracy": val["accuracy"],
                    "val_macro_f1": val["macro_f1"],
                    "lr": scheduler.get_last_lr()[0],
                    "elapsed_s": time.time() - t0,
                }
                history.append(record)
                running, n_running = 0.0, 0
                improved = value > best["value"]
                if improved:
                    best = {"value": value, "step": step, "epoch": record["epoch"]}
                    clf.save(ckpt_dir)
                    bad_evals = 0
                else:
                    bad_evals += 1
                print(
                    f"  ep {record['epoch']:.2f} step {step}/{total_steps} "
                    f"loss {record['train_loss']:.4f} val_acc {val['accuracy']:.4f} "
                    f"val_f1 {val['macro_f1']:.4f}{' *' if improved else ''} "
                    f"({record['elapsed_s']:.0f}s)",
                    flush=True,
                )
                if bad_evals >= tcfg.early_stopping_patience:
                    stopped_early = True
                    break
        if stopped_early:
            break

    return {
        "history": history,
        "best": best,
        "steps": step,
        "planned_steps": total_steps,
        "stopped_early": stopped_early,
        "train_time_s": time.time() - t0,
    }


# --------------------------------------------------------------------------- per-type builders
def _build_and_train(
    cfg: ExperimentConfig,
    splits: dict[str, pd.DataFrame],
    label_names: list[str],
    seed: int,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[dict[str, Any], int]:
    """Build the model named by ``cfg.model.type``, train it, save the best checkpoint.

    Args:
        cfg: Experiment config.
        splits: ``train``/``val`` frames.
        label_names: Class names.
        seed: Training seed.
        ckpt_dir: Checkpoint directory.
        device: Device for neural models.

    Returns:
        ``(train_summary, num_parameters)``.
    """
    tr_texts = splits["train"][TEXT_COL].tolist()
    tr_labels = splits["train"][LABEL_COL].to_numpy()
    va_texts = splits["val"][TEXT_COL].tolist()
    va_labels = splits["val"][LABEL_COL].to_numpy()
    m = cfg.model

    if m.type == "tfidf_logreg":
        assert m.tfidf is not None and m.logreg is not None  # guaranteed by validate_config
        t0 = time.time()
        pipe = build_tfidf_logreg(m.tfidf, m.logreg, seed).fit(tr_texts, tr_labels)
        clf: TextClassifier = SklearnTextClassifier(pipe, label_names)
        clf.save(ckpt_dir)
        n_params = int(pipe.named_steps["clf"].coef_.size + pipe.named_steps["clf"].intercept_.size)
        val = classification_metrics(va_labels, clf.predict(va_texts), label_names)
        summary = {
            "history": [{"val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]}],
            "best": {"value": val["accuracy"]},
            "train_time_s": time.time() - t0,
            "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_),
        }
        return summary, n_params

    tcfg = cfg.training
    assert tcfg is not None
    if m.type == "bilstm":
        assert m.bilstm is not None
        vocab = Vocab.build(
            tr_texts, m.bilstm.min_freq, m.bilstm.max_vocab_size, m.bilstm.lowercase
        )
        net = BiLSTMClassifier(len(vocab), len(label_names), m.bilstm)
        nclf: TorchTextClassifier = BiLSTMTextClassifier(
            net, vocab, m.bilstm, label_names, cfg.data.max_length, tcfg.eval_batch_size, device
        )
        extra = {"vocab_size": len(vocab)}
    else:
        model, tokenizer = build_hf_classifier(m.name, label_names, cfg.data.max_length)
        nclf = HFTextClassifier(model, tokenizer, label_names, tcfg.eval_batch_size, device)
        extra = {}
    n_params = count_parameters(nclf.model)
    summary = train_neural(nclf, tr_texts, tr_labels, va_texts, va_labels, tcfg, seed, ckpt_dir)
    return summary | extra, n_params


# --------------------------------------------------------------------------- run
def finished_run_matches(results_dir: Path, cfg: ExperimentConfig) -> bool:
    """Check whether a run already finished with exactly this config (resume / skip logic).

    Args:
        results_dir: The run's results directory.
        cfg: The config the caller is about to run.

    Returns:
        ``True`` if ``metrics.json`` exists and was produced by ``cfg``; ``False`` if absent.

    Raises:
        RuntimeError: If the finished run used a different config (it must be archived, not
            silently reused or overwritten).
    """
    path = results_dir / "metrics.json"
    if not path.exists():
        return False
    done = dict(json.loads(path.read_text(encoding="utf-8")).get("config") or {})
    want = config_to_dict(cfg)
    # The grid definition does not change a single run (extending a grid must reuse points).
    done.pop("tuning", None)
    want.pop("tuning", None)
    # Runs finished before the optional `defense` section existed are clean runs.
    if want.get("defense") is None:
        want.pop("defense", None)
        done.pop("defense", None)
    if done != want:
        raise RuntimeError(f"{results_dir} was produced by a different config; archive it first")
    return True


def run_training(
    cfg: ExperimentConfig,
    seed: int,
    results_dir: Path | None = None,
    ckpt_dir: Path | None = None,
    evaluate_test: bool = True,
    device: str | None = None,
    splits: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Train one (config, seed) and write checkpoint + results.

    Args:
        cfg: Experiment config.
        seed: Training seed.
        results_dir: Override for ``results/<experiment>/<seed>``.
        ckpt_dir: Override for ``checkpoints/<experiment>/<seed>``.
        evaluate_test: Evaluate on test. ``False`` for hyperparameter tuning, which must only
            ever look at validation.
        device: Device override (default auto).
        splits: Pre-loaded splits (tests); default reads ``data/processed``.

    Returns:
        The metrics dict written to ``metrics.json``.

    Raises:
        FileExistsError: If results for this run already exist (results are never overwritten).
    """
    results_dir = results_dir or resolve_path("results") / cfg.experiment_name / str(seed)
    ckpt_dir = ckpt_dir or resolve_path("checkpoints") / cfg.experiment_name / str(seed)
    if results_dir.exists():
        raise FileExistsError(f"Results already exist: {results_dir}")
    if ckpt_dir.exists():  # stale checkpoint from an interrupted run (no results written)
        shutil.rmtree(ckpt_dir)

    t_run = time.time()
    set_seed(seed)
    dev = get_device(device)
    splits = splits or load_processed(cfg.data.dataset, cfg.data.processed_dir)
    defense_info = None
    if cfg.defense is not None:  # Phase 4: clean train split + the defense's added examples
        from src.defenses import apply_defense

        splits, defense_info = apply_defense(cfg, seed, splits)
    label_names = list(DATASET_SPECS[cfg.data.dataset].label_names)
    print(f"[{cfg.experiment_name} seed={seed}] device={dev} train={len(splits['train'])}")

    summary, n_params = _build_and_train(cfg, splits, label_names, seed, ckpt_dir, dev)

    best = load_classifier(ckpt_dir, device=str(dev))  # evaluate exactly what was saved
    va = splits["val"]
    metrics: dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "seed": seed,
        "config": config_to_dict(cfg),
        "model_type": cfg.model.type,
        "num_parameters": n_params,
        "checkpoint_bytes": dir_size_bytes(ckpt_dir),
        "checkpoint_dir": str(ckpt_dir),
        "device": str(dev),
        "hardware": hardware_info(dev),
        "data_sha256": {r: fingerprint(splits[r]) for r in ("train", "val")},
        "defense": defense_info,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sklearn": sklearn.__version__,
        },
        "train": summary,
        "val": classification_metrics(
            va[LABEL_COL], best.predict(va[TEXT_COL].tolist()), label_names
        ),
    }
    if evaluate_test:
        te = splits["test"]
        t0 = time.time()
        probs = best.predict_proba(te[TEXT_COL].tolist())
        metrics["test_inference_s"] = time.time() - t0
        metrics["data_sha256"]["test"] = fingerprint(te)
        preds = probs.argmax(axis=1)
        metrics["test"] = classification_metrics(te[LABEL_COL], preds, label_names)
        results_dir.mkdir(parents=True)
        pred_df = pd.DataFrame(
            {"test_idx": np.arange(len(te)), "label": te[LABEL_COL], "pred": preds}
        )
        for k, name in enumerate(label_names):
            pred_df[f"prob_{name}"] = probs[:, k]
        pred_df.to_csv(results_dir / "predictions_test.csv", index=False)
        _write_report(results_dir / "classification_report.txt", metrics)
    metrics["timing"] = {
        "train_s": summary["train_time_s"],
        "test_inference_s": metrics.get("test_inference_s"),
        "total_s": time.time() - t_run,
    }
    save_json(metrics, results_dir / "metrics.json")
    msg = f"val_acc={metrics['val']['accuracy']:.4f}"
    if evaluate_test:
        msg += (
            f" test_acc={metrics['test']['accuracy']:.4f} test_f1={metrics['test']['macro_f1']:.4f}"
        )
    print(f"[{cfg.experiment_name} seed={seed}] done: {msg}")
    return metrics


def _write_report(path: Path, metrics: dict[str, Any]) -> None:
    """Human-readable per-class report for the test set.

    Args:
        path: Output text file.
        metrics: Metrics dict containing ``test``.
    """
    t = metrics["test"]
    lines = [
        f"{metrics['experiment_name']} seed={metrics['seed']}",
        f"accuracy={t['accuracy']:.4f} macro_f1={t['macro_f1']:.4f} n={t['n']}",
        f"{'class':>12} {'precision':>9} {'recall':>9} {'f1':>9} {'support':>8}",
    ]
    for name, r in t["per_class"].items():
        lines.append(
            f"{name:>12} {r['precision']:>9.4f} {r['recall']:>9.4f} {r['f1']:>9.4f} "
            f"{r['support']:>8}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description="Train one model config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="default: every seed in config")
    parser.add_argument("--device", default=None, help="e.g. cpu, cuda (default: auto)")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip seeds already finished with this exact config (error if config differs)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(resolve_path(args.config))
    seeds = [args.seed] if args.seed is not None else cfg.seeds
    for seed in seeds:
        results_dir = resolve_path(args.results_root) / cfg.experiment_name / str(seed)
        if args.skip_existing and finished_run_matches(results_dir, cfg):
            print(f"[{cfg.experiment_name} seed={seed}] skip: already finished with this config")
            continue
        run_training(
            cfg,
            seed,
            results_dir=results_dir,
            ckpt_dir=resolve_path(args.checkpoint_root) / cfg.experiment_name / str(seed),
            device=args.device,
        )


if __name__ == "__main__":
    main()
