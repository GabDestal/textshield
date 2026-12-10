# TextShield — instructions for Claude Code

## Context
NLP final project (CentraleSupélec, B. Dallard) — **Option 10: Adversarial Robustness for Text Classification**.
Solo project. Graded on: implementation (30), experimentation (20), error analysis (15), report (15),
demo (10), docs (5), Docker (5). AI-written work must be understood and defended by the author:
**explain every non-trivial design choice in your reply so I can justify it in the report and video.**

## Hard rules
- Do NOT copy model implementations from GitHub/tutorials. Use libraries (transformers, datasets,
  textattack, scikit-learn, sentence-transformers) and write our own glue code.
- Python 3.10. Type hints everywhere. Google-style docstrings on every function/class. PEP8 (ruff).
- No magic numbers: every hyperparameter lives in `configs/*.yaml`.
- Reproducibility: call `models.utils.set_seed(seed)` at every entry point; log seed + config with results.
- Every new module gets unit tests in `tests/`. Run `pytest -q` after each change.
- Results go to `results/<experiment_name>/` as JSON + CSV. Never overwrite existing results.
- Checkpoints go to `checkpoints/` (git-ignored). The `models/` folder holds CODE only.
- Work in small steps. Stop after each phase and summarize what was done and why.

## Compute budget
Google Colab T4 (free tier). Defaults: DistilBERT, max_len 128, 2–3 epochs,
attacks on a fixed random subset of 500–1000 test examples (same subset for every model).

## Experimental design
| Axis | Values |
|---|---|
| Datasets | SST-2 (binary sentiment). AG News (4-class topic) dropped for compute: Future Work |
| Models | TF-IDF + LogReg (baseline 1), BiLSTM or TextCNN (baseline 2), DistilBERT, RoBERTa-base |
| Attacks | char-level: DeepWordBug · word-level: TextFooler, PWWS · sentence-level: paraphrase / back-translation |
| Defenses | adversarial training, data augmentation (EDA / back-translation), stretch: certified (IBP) |

**Ablations (≥3):** attack granularity; adversarial training on/off + ratio of adversarial examples;
augmentation type; model capacity/pretraining.

**Metrics:** clean accuracy, attack success rate, adversarial accuracy, avg % words perturbed,
avg queries, semantic similarity (sentence-transformers cosine), macro-F1.

**Significance:** 3 seeds per config, bootstrap 95% CIs, McNemar test between paired models.

**Error analysis:** label ≥100 successful attacks by type (synonym swap, typo, negation/meaning flip,
named-entity change, semantic drift, label-preserving vs label-changing). Export to CSV for manual review.

## Module responsibilities
- `data/scripts/download_data.py` — fetch datasets (HF `datasets`) into `data/raw/`
- `src/preprocessing.py` — cleaning, tokenization, splits → `data/processed/`
- `models/baseline.py` — TF-IDF+LogReg, BiLSTM/TextCNN
- `models/advanced.py` — transformer classifiers (HF wrappers)
- `models/utils.py` — seeds, config loading, device, I/O helpers
- `src/training.py` — training loops (clean + adversarial training)
- `src/attacks.py` — TextAttack recipes + custom sentence-level attack
- `src/defenses.py` — adversarial training data generation, augmentation
- `src/evaluation.py` — metrics, bootstrap CIs, McNemar, error-analysis export
- `src/analysis.py` — Phase 5: defenses error analysis, BiLSTM hypotheses, capacity ablation → `results/analysis/`
- `src/report.py` — report figures (`report/figures/`) and `report/numbers.md` (every number + its source)
- `src/inference.py` — load model, predict, used by `app.py`
- `src/hub.py` — publish the demo checkpoints to the HF Hub (model cards from results); `src/demo.py` downloads them at pinned, checksummed commits
- `app.py` — Streamlit demo (input → prediction → live attack → highlighted diff, confidence, latency, model size)

## Known pitfalls
- SST-2 splits (manifest v2): train = full GLUE train (67k phrase-level examples, no carve-out);
  val = GLUE validation (872 sentences), used ONLY for early stopping / model selection / tuning;
  test = labelled sentence-level SST-2 test (1,821, `SetFit/sst2`), the only split numbers are
  reported on. Train texts appearing verbatim in val/test are removed (leakage). SetFit writes
  brackets as PTB tokens (`-lrb-`/`-rrb-`); cleaning maps them back to `(`/`)` like GLUE.
  v1 (val carved from phrase-level train) inflated val by ~10 pp and biased selection toward
  memorisation; v1 results are archived under `results/_archive/sst2_splits_v1/`.
- TextAttack pins/depends on specific library versions and some recipes (TextFooler's USE constraint)
  pull in tensorflow_hub. Check compatibility first; pin exact versions in requirements.txt once it works.
- Attacks (`src/attacks.py`, `configs/attacks.yaml`): run TextFooler one process at a time on a
  16 GB machine (TF + USE + the counter-fitted embedding cache; 3-5 parallel processes hit
  MemoryError / paging-file errors). TextFooler needs NLTK's `averaged_perceptron_tagger_eng`,
  which TextAttack 0.3.11 does not download (`src.attacks.ensure_nltk_resources` does). Sentence-embedding cosine is NOT a label-preservation check: a typo can score
  lower than an antonym (see `docs/backtranslation_attack.md`).
- Wrap HF models with `textattack.models.wrappers.HuggingFaceModelWrapper` (or a custom wrapper for BiLSTM).

## Roadmap
- [x] Phase 1 — data download + preprocessing + tests
- [x] Phase 2 — baselines (TF-IDF+LR, BiLSTM) + DistilBERT fine-tuning, clean accuracy
- [x] Phase 3 — attacks on all models, robustness table
- [x] Phase 4 — defenses + ablations, 3 seeds, significance tests
- [x] Phase 5 — error analysis export + notebooks/analysis.ipynb (`src/analysis.py`, `results/analysis/sst2/`)
- [x] Phase 6 — Streamlit demo + Dockerfile verified (PR #14)
- [x] Phase 7 — README completion, report figures (`src/report.py`, `report/figures/`, `report/numbers.md`)

## Future Work
- AG News (4-class topic): download/preprocessing code supports it, but no model, attack or
  defense was run on it (compute). Everything in results/ is SST-2.
