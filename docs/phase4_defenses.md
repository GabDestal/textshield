# Phase 4: defenses (design, not run yet)

Scope: SST-2, DistilBERT and BiLSTM, 3 seeds (42, 43, 44). AG News waits until this phase is
done on SST-2.

## 1. Defenses

All defenses keep the clean model's architecture, hyperparameters, early stopping and model
selection on the clean validation set (`configs/distilbert_sst2.yaml`, `configs/bilstm_sst2.yaml`).
They only add examples to the training set, and every defended model is **trained from
scratch** with the same seed as the clean model it is compared to.

### 1.1 Source examples (shared by every defense)

- **Source pool S:** train phrases with at least 8 words (31,105 of 66,977). Shorter phrases (e.g.
  `"good"`) leave an attack nothing to change. S is sampled once (seed 42) and is the same for
  every defense and model.
- **Budget:** r × |train| added examples, with **r = 10%** (6,698) as the main setting.
- **Same originals across defenses:** for a given (model, seed), EDA and back-translation augment
  exactly the source phrases that produced that seed's adversarial examples. The three defenses
  therefore differ only in *how* the added text was made, not in which sentences or how many.

### 1.2 Adversarial training (AT)

- **Generation:** attack the source phrases against the **clean model of the same seed** and keep
  the successful adversarial examples, with their **gold** label.
  - Half the budget comes from DeepWordBug (character level), half from TextFooler (word level).
  - Query budget 2,000, as in Phase 3.
- **Held-out attacks:**
  - PWWS: word level, but it draws on a different synonym source (WordNet instead of
    counter-fitted embeddings).
  - Back-translation: sentence level.

  So the evaluation shows both robustness to the attacks used in training and transfer to
  attacks that were not.
- **Static, one round:** adversarial examples are generated once, against the clean model, then
  added to the training set (TextAttack's own adversarial training regenerates each epoch,
  which costs about 3× more). Static AT can overfit to the clean model's specific weaknesses;
  the adaptive re-attack in section 2 measures exactly that.
- **Ratio ablation (CLAUDE.md):** r ∈ {2.5%, 5%, 10%}. The smaller sets are nested random subsets
  of the 10% set, so the comparison is monotone: same pool, no extra generation.

### 1.3 Data augmentation (attack-agnostic)

- **EDA:** `textattack.augmentation.EasyDataAugmenter` (synonym replacement, random insertion,
  swap, deletion), one augmented copy per source phrase, gold label.
  - Caveat: EDA's synonyms come from WordNet, as PWWS's do, so PWWS is not fully held out for EDA.
- **Back-translation:** MarianMT en→fr→en or en→de→en (pivot drawn per phrase, seed 42), top-1
  beam per hop, gold label. This is generated once for S and is model-independent.
  - Caveat: it uses the same translation models as the back-translation attack, so that attack
    is not held out for this defense. The report states this.

### 1.4 Configs

| Experiment | Defense | Added examples |
|---|---|---|
| `{m}_sst2` | none (existing) | 0 |
| `{m}_sst2_at10` / `_at5` / `_at2p5` | adversarial (DWB + TF) | 10 / 5 / 2.5% |
| `{m}_sst2_eda10` | EDA | 10% |
| `{m}_sst2_bt10` | back-translation | 10% |

Here `m` ∈ {distilbert, bilstm}: 5 defended configs × 2 models × 3 seeds = **30 trained models**.

- Each config inherits from the clean config and adds a `defense:` section: `type`, `ratio`,
  `recipes`, `source_min_words`, and the pool path.
- Generated training examples go to `data/processed/sst2/defenses/<model>/<seed>/` with a
  manifest (source hashes, recipe, checkpoint hash of the clean model).
- Their hashes are logged in the defended model's `metrics.json`.
- Optional stretch, DistilBERT only: AT-10 with DWB only vs TF only, i.e. the granularity of the
  training attack (+2 configs, about +1.2 GPU h).

## 2. Evaluation: adaptive re-attack

- **Re-attack from scratch:** every defended checkpoint is attacked again with DeepWordBug,
  TextFooler, PWWS and back-translation. That's 30 models × 4 attacks = **120 runs**.
  - Same 500-example subset, query budget 2,000 and similarity model as Phase 3.
  - Back-translation uses the calibrated τ.
  - No adversarial example from the clean model is reused: the attack searches against the
    defended model.
- **Already enforced by the code:** `run.json` pins the checkpoint hash, so a defended model can
  only produce its own new runs, and `check_comparable` refuses to put runs with a different
  budget or subset in one table.
- **Clean accuracy** is on the full test set (1,821), from training's `predictions_test.csv`.
- **Prerequisite:** τ must be fixed (labelling + the pre-registered rule) before any
  back-translation attack on a defended model, so that all of them share one τ.

## 3. Statistics

Per example *i*, the outcome is:

- **clean:** correct on test sentence *i* (1,821 sentences);
- **under attack:** the model survives the attack on subset example *i*, i.e. `result == failed`
  (500 examples). Skipped examples (wrong before the attack) and successful attacks count as 0.

Each model is attacked adaptively, so the adversarial texts differ between models. The pairing
is on the **original example**: did each model survive an attack on it? That's the question
robustness asks.

- **Bootstrap 95% CIs:**
  - Resample examples with replacement: 10,000 resamples, percentile intervals, numpy RNG
    seeded from the config.
  - The statistic is the seed-averaged accuracy (the mean of the 3 seeds' 0/1 per example), so
    the CI reflects which examples were drawn; the ± std over seeds is reported next to it.
  - Both per-model accuracies and **paired differences** (defended − clean, resampling the same
    indices for both) get intervals. The difference CI is the one the conclusions use.
  - A hierarchical bootstrap over seeds is not meaningful with 3 seeds.
- **McNemar tests:**
  - Paired defended vs clean with the **same seed**, on clean accuracy (1,821) and on accuracy
    under each attack (500).
  - Exact binomial version when fewer than 25 examples change outcome (statsmodels is not
    installed; `scipy.stats.binomtest` does it), χ² with continuity correction otherwise.
  - All 3 seeds are reported, so seeds aren't pooled into one pseudo-replicated test.
  - A difference is called significant only if it holds for all 3 seeds after Holm–Bonferroni
    correction over the comparisons in one table: 5 defenses × 2 models × 5 metrics (clean + 4
    attacks) = 50 per seed.
- **Code:** `src/evaluation.py` gets `bootstrap_ci`, `paired_bootstrap_diff`, `mcnemar` and
  `holm`, unit-tested on cases with known answers.

## 4. Run plan and cost

**Timing basis:**

| Step | Time | Source |
|---|---|---|
| DistilBERT training, T4 | 314 s per seed | measured; +10% data ≈ 5.8 min |
| DistilBERT, 3 recipes on 500, T4 | 6.4 min per seed | measured; ×1.5 for harder defended models + 1 min back-translation ≈ 10.5 min |
| BiLSTM training, laptop CPU | 27 min per seed | measured |
| BiLSTM training, T4 | ~4 min | not measured, estimate |
| BiLSTM, 3 recipes, laptop CPU | 7.6 min per seed | measured; ×1.5 ≈ 11.5 min |
| AT generation, DistilBERT (T4) | ≈ 0.10 s per DWB success, 0.32 s per TF success → 3,349 each ≈ 24 min per seed | from the per-example times of the subset runs |
| AT generation, BiLSTM (laptop CPU) | ≈ 0.16 s and 0.48 s per success ≈ 36 min per seed | same |

**Plan (seed-major within each stage, everything resumable):**

| # | Stage | Where | Estimate |
|---|---|---|---|
| 0 | τ calibration from your labels; transformer back-translation results | local | none (you label) |
| 1 | Implement `src/defenses.py`, the `defense:` config section, stats functions, tests | local | none |
| 2a | AT generation, DistilBERT, 3 seeds | Kaggle T4 | 1.2 h |
| 2b | Back-translation augmentation for S (once) | Kaggle T4 | 0.2 h |
| 2c | AT generation, BiLSTM, 3 seeds; EDA (seconds) | laptop | 1.8 h |
| 3a | Train DistilBERT, 5 configs × 3 seeds | Kaggle T4 | 1.5 h |
| 3b | Train BiLSTM, 5 configs × 3 seeds | Kaggle T4 | 1.0 h (estimate; measured in the first version) |
| 4a | Attack DistilBERT, 15 models × 4 attacks | Kaggle T4 | 2.6 h |
| 4b | Attack BiLSTM, 15 models × 4 attacks | laptop, one process | 2.9 h |
| 5 | Bootstrap, McNemar, tables | local | minutes |
| | Notebook overhead (install, data, gate ≈ 15 min × 4 versions) | Kaggle | 1.0 h |

**Total: about 7.5 Kaggle GPU hours**, split over 4 notebook versions (each under the 12 h
session limit; the weekly quota is 30 h), plus about 4.7 laptop hours, run one process at a time
per the memory pitfall.

- **Ratio ablation share:** AT-2.5 and AT-5 together are 40% of training and attack time. If
  time gets short, they go last in the seed-major order, so the main comparison (clean, AT-10,
  EDA-10, BT-10) finishes first.
- **All-Kaggle alternative:** moving the two BiLSTM CPU stages (2c and 4b) to Kaggle adds about
  4.7 h, more on Kaggle's slower 2-thread CPU. They are CPU-bound, so the GPU doesn't help. That
  makes about 12–13 h in total, which is why they stay on the laptop.
