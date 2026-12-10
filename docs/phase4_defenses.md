# Phase 4: defenses (run; results in `results/defenses/sst2/`)

Scope: SST-2, DistilBERT and BiLSTM, 3 seeds (42, 43, 44). AG News was dropped (Future Work
in README).

Code: `src/defenses.py` (generation, `apply_defense`), `src/training.py` (a config with a
`defense:` section), `src/evaluation.py` (statistics), `configs/defenses.yaml` (shared settings),
`configs/{distilbert,bilstm}_sst2_{at10,at5,at2p5,eda10,bt10}.yaml` (defended experiments),
`notebooks/kaggle_defenses.ipynb` (Kaggle runs).

## 1. Defenses

All defenses keep the clean model's architecture, hyperparameters, early stopping and model
selection on the clean validation set (`configs/distilbert_sst2.yaml`, `configs/bilstm_sst2.yaml`).
They only add examples to the training set, and every defended model is **trained from
scratch** with the same seed as the clean model it is compared to.

### 1.1 Source examples (shared by every defense)

- **Source pool S:** train phrases with at least 8 words (31,105 of 66,977), shuffled once
  (seed 42), first 12,000 kept. Shorter phrases (e.g. `"good"`) leave an attack nothing to
  change. S is the same for every defense, model and seed.
- **Budget:** r × |train| added examples, with **r = 10%** (6,698) as the main setting.
- **Same originals across defenses:** for a given (model, seed), EDA and back-translation augment
  exactly the source phrases that produced that seed's adversarial examples. The three defenses
  therefore differ only in *how* the added text was made, not in which sentences or how many.
- **Gold labels** everywhere, and an added text equal to a validation or test text is dropped
  (leakage guard; the count is logged).

### 1.2 Adversarial training (AT)

- **Generation:** attack S against the **clean model of the same seed** and keep the successful
  adversarial examples, with their **gold** label.
  - Half the budget comes from DeepWordBug (character level), half from TextFooler (word level).
  - Each recipe walks its own interleaved half of S (positions 0, 2, 4, … and 1, 3, 5, …) in
    order until it has its 3,349 successes, so a phrase yields at most one example. 6,000
    phrases per recipe leave margin: the lowest Phase 3 success rate (BiLSTM × DeepWordBug,
    75% ASR × ~90% correct) needs about 5,000. A shortfall is recorded in the manifest, never
    padded.
  - Query budget 2,000, as in Phase 3. Per-phrase seeds make a resumed generation identical to
    an uninterrupted one.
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
- **Limitation: label noise from TextFooler.** The manual labels
  (`results/labelling/sst2_seed42/error_analysis/`) show that about 40% of TextFooler's
  successful attacks (14/34: 10 `no`, 4 `unsure`) change the label: the "adversarial" text
  really says something else, e.g. a word swapped for an antonym-like neighbour. AT keeps the
  *gold* label of the source phrase, so about 40% of the TextFooler half of the AT data (about
  20% of all AT examples) is likely mislabelled. DeepWordBug's typos preserved the label in
  33/33. So AT here mixes robustness training with label noise, which can cost clean accuracy
  and blur the TextFooler result. This is reported as a limitation and not corrected (filtering
  would need a label-preservation check on 3,349 examples per model and seed; similarity scores
  do not separate the two, see `docs/backtranslation_attack.md`). The same labels give the
  **valid ASR** column of the robustness table: ASR × the attack's label-preservation rate.
- **Ratio ablation (CLAUDE.md):** r ∈ {2.5%, 5%, 10%}. The smaller sets are nested random subsets
  of the 10% set (one fixed permutation per recipe, prefixes taken), so the comparison is
  monotone: same pool, no extra generation.

### 1.3 Data augmentation (attack-agnostic)

- **EDA:** `textattack.augmentation.EasyDataAugmenter` (synonym replacement, random insertion,
  swap, deletion, 10% of words), one augmented copy per source phrase, gold label, seeded per
  phrase.
  - Caveat: EDA's synonyms come from WordNet, as PWWS's do, so PWWS is not fully held out for EDA.
- **Back-translation:** MarianMT en→fr→en or en→de→en (pivot drawn per phrase, seed 42), top-1
  beam per hop, gold label. It is generated once for S and is model-independent.
  - Caveat: it uses the same translation models as the back-translation attack, so that attack
    is not held out for this defense. The report states this.

### 1.4 Configs and data

| Experiment | Defense | Added examples |
|---|---|---|
| `{m}_sst2` | none (existing) | 0 |
| `{m}_sst2_at10` / `_at5` / `_at2p5` | adversarial (DWB + TF) | 10 / 5 / 2.5% |
| `{m}_sst2_eda10` | EDA | 10% |
| `{m}_sst2_bt10` | back-translation | 10% |

Here `m` ∈ {distilbert, bilstm}: 5 defended configs × 2 models × 3 seeds = **30 trained models**.

- Each config inherits from the clean config and adds `defense: {type, ratio, base_experiment}`.
  Shared settings (source pool, recipes, EDA, back-translation, statistics) are in
  `configs/defenses.yaml`.
- Generated examples go to `data/processed/sst2/defenses/` and are **committed**, like the
  back-translation attack's pool (attack search and beam search are not bit-reproducible):
  - `backtranslation_pool.parquet` (+ `.json` manifest), once;
  - `adversarial/<clean experiment>/<seed>/`: `adversarial.csv`, `attempts.csv` (every attacked
    phrase), `run.json` (checkpoint hash, source hash, budget, targets), `manifest.json`
    (per-recipe ASR, shortfall, file hash);
  - `eda/<clean experiment>/<seed>/`: `eda.csv`, `manifest.json`.
- The defended model's `metrics.json` logs under `defense` what was added: counts, the hashes of
  the files read, of the additions, and of the clean train split.
- Optional stretch, DistilBERT only: AT-10 with DWB only vs TF only, i.e. the granularity of the
  training attack (+2 configs, about +1.2 GPU h).

## 2. Evaluation: adaptive re-attack

- **Re-attack from scratch:** every defended checkpoint is attacked again with DeepWordBug,
  TextFooler, PWWS and back-translation. That's 30 models × 4 attacks = **120 runs**.
  - Same 500-example subset, query budget 2,000 and similarity model as Phase 3.
  - Back-translation uses the calibrated τ = 0.70.
  - No adversarial example from the clean model is reused: the attack searches against the
    defended model.
- **Back-translation is a weak, non-adaptive attack.** It only picks among a fixed pool of
  about 13 pre-computed paraphrases per sentence, and that pool never depends on the model
  (about 13 queries instead of up to 2,000). So its ASR is not directly comparable to the
  TextAttack attacks': it is a lower bound for sentence-level paraphrase attacks, and a defense
  that lowers it shows robustness to these particular paraphrases, not to a paraphrase search.
- **Already enforced by the code:** `run.json` pins the checkpoint hash, so a defended model can
  only produce its own new runs, and `check_comparable` refuses to put runs with a different
  budget or subset in one table.
- **Clean accuracy** is on the full test set (1,821), from training's `predictions_test.csv`.

## 3. Statistics

Per example *i*, the outcome is:

- **clean:** correct on test sentence *i* (1,821 sentences);
- **under attack:** the model survives the attack on subset example *i*, i.e. `result == failed`
  (500 examples). Skipped examples (wrong before the attack) and successful attacks count as 0.

Each model is attacked adaptively, so the adversarial texts differ between models. The pairing
is on the **original example**: did each model survive an attack on it? That's the question
robustness asks.

**Primary test: paired bootstrap, Holm-corrected.**

- The statistic is the **seed-averaged correctness** per example (the mean of the 3 seeds'
  0/1), for the defended and the clean model.
- **10,000 resamples** of the examples with replacement, the *same* indices for both models;
  the quantity is **defended − clean**. Percentile 95% intervals for each accuracy and for the
  difference (numpy RNG, seed from `configs/defenses.yaml`).
- Two-sided p-value by inverting the percentile interval:
  `p = 2 (1 + #{resampled differences on the far side of 0}) / (1 + 10,000)`, capped at 1.
- **Holm–Bonferroni across all comparisons** of the report: 5 defenses × 2 models × 5 metrics
  (clean + 4 attacks) = 50. A difference is **significant** iff its Holm-adjusted p < 0.05.
  The intervals are reported unadjusted.
- The ± std over the 3 seeds is reported next to each accuracy. A hierarchical bootstrap over
  seeds is not meaningful with 3 seeds.

**Secondary: per-seed McNemar, not a gate.**

- Defended vs clean with the **same seed**, on the same outcomes. Exact binomial version when
  fewer than 25 examples change outcome (`scipy.stats.binomtest`), χ² with continuity
  correction otherwise.
- Reported as **"consistent in k/3 seeds"**: the seeds where McNemar gives p < 0.05 *and* points
  the same way as the bootstrap difference. It shows whether an effect holds per training run;
  it does not decide significance.

**Code:** `paired_bootstrap`, `mcnemar`, `holm`, `defense_report` in `src/evaluation.py`, unit-tested
on cases with known answers. `python -m src.evaluation --defense-report results/defenses/sst2`
builds `comparisons.csv` from whatever runs are finished (and lists the missing ones).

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
| AT generation, BiLSTM (laptop CPU) | measured: 0.04 s and 0.13 s per success, ≈ 10 min per seed (ASR on the source phrases: DWB 68-73%, TF 97%) | `data/processed/sst2/defenses/adversarial/bilstm_sst2/*/manifest.json` |

**Plan (10% runs first, seed-major within each stage, everything resumable):**

| Version | Stage | Where | Estimate |
|---|---|---|---|
| — | τ calibration, implementation and tests | local | done |
| **Kaggle v1** | back-translation pool for S (once) | T4 | 0.25 h |
| | AT generation, DistilBERT, 3 seeds; EDA (seconds) | T4 | 1.2 h |
| | train DistilBERT AT-10, EDA-10, BT-10 × 3 seeds | T4 | 0.9 h |
| | attack those 9 models × 4 attacks | T4 | 1.6 h |
| | install, data check, gate | T4 | 0.25 h |
| laptop | AT generation BiLSTM, 3 seeds; EDA | CPU | done: 0.5 h measured (DWB 2 min, TF 7-8 min per seed) |
| **Kaggle v2** (`VERSION = 2`; attach v1's output) | train BiLSTM all 5 configs (10% first) + DistilBERT AT-5, AT-2.5, × 3 seeds | T4 | 1.0 + 0.6 h |
| | attack DistilBERT AT-5, AT-2.5 (6 models × 4) | T4 | 1.0 h |
| | install, data check, gate | T4 | 0.25 h |
| laptop | attack BiLSTM, 15 models × 4 attacks, one process | CPU | done: 0.8 h measured (estimate was 2.9 h) |
| local | bootstrap, McNemar, tables | CPU | minutes |

**Total: about 7.1 Kaggle GPU hours** in 2 notebook versions (each under the 12 h session
limit; the weekly quota is 30 h), plus about 3.4 laptop hours, run one process at a time per the
memory pitfall. v1 is the main DistilBERT comparison (clean, AT-10, EDA-10, BT-10) on its own,
so it can be analysed while the rest runs.

- **Ratio ablation share:** AT-2.5 and AT-5 together are 40% of training and attack time, so they
  come after the 10% runs.
- **All-Kaggle alternative:** moving the two BiLSTM CPU stages to Kaggle adds about 4.7 h, more
  on Kaggle's slower 2-thread CPU. They are CPU-bound, so the GPU doesn't help. That makes about
  12 h in total, which is why they stay on the laptop.
