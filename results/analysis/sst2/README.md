# Phase 5 analysis — SST-2 (defenses error analysis, BiLSTM hypotheses, capacity ablation)

Derived from `results/` (and local checkpoints for the transfer check and hypothesis 1) by
`python -m src.analysis` (settings: `configs/analysis.yaml`; statistics: `configs/defenses.yaml`).
Every CSV here is rebuilt on each call. All numbers for the report, with their source, are in
`report/numbers.md`.

| File | Contents |
|---|---|
| `vocab_hypothesis.csv` | Hypothesis 1: `<unk>` rate of perturbed words (BiLSTM) vs WordPiece subwords per word (DistilBERT), seed 42, per attack |
| `capacity_hypothesis.csv` | Hypothesis 2: clean-accuracy cost of AT vs parameter count, training loss at the selected checkpoint |
| `capacity_comparisons.csv` | Capacity/pretraining ablation: TF-IDF → BiLSTM → DistilBERT → RoBERTa, paired bootstrap + Holm (15 comparisons) + McNemar k/3 |
| `transitions.csv` | Per defended model × metric: examples fixed / broken / both right / both wrong vs the clean model (summed over 3 seeds) |
| `effort.csv` | Successful-attack effort (% words perturbed, queries, similarity), clean vs defended |
| `transfer.csv` | The clean model's successful adversarial examples replayed on the defended models and on a clean model of another seed (control) |
| `at_label_noise.csv` | Expected mislabelled AT examples per recipe (count × (1 − label-preservation rate)) |

## Hypothesis 1 — the BiLSTM's word vocabulary turns DeepWordBug's typos into `<unk>`

**Premise: supported. As the explanation of why the BiLSTM gains nothing from defenses: not
supported.**

- For the BiLSTM, **94%** of the words DeepWordBug perturbs in successful attacks map to `<unk>`
  (clean, 819 words); **91%** for AT-10, whose vocabulary grew from 13,388 to 14,400 tokens with
  the AT data and absorbed 20% of its training typos (80% of the pool's typos are still `<unk>`
  for it). New random typos at attack time are almost never the ones seen in training.
- DistilBERT never produces `[UNK]` (0%): a perturbed word goes from **1.34 to 2.83** WordPiece
  subwords on average (AT-10: 1.38 → 2.73), so part of the original spelling survives.
- But DistilBERT's AT gain against DeepWordBug is not significant either (+2.5 pp, Holm p = 1),
  so `<unk>` does not explain a BiLSTM-vs-DistilBERT difference on DeepWordBug. The two models
  differ on the **word-level** attacks (DistilBERT AT-10: TextFooler +3.4*, PWWS +4.9*; BiLSTM
  AT-10: +0.7, +1.7, n.s.), and there only **20–30%** of the BiLSTM's perturbed words are
  `<unk>`: most substitutes are known words.
- Consistent with `<unk>` making the BiLSTM's DeepWordBug behaviour arbitrary: AT-10 reshuffles
  30% of DeepWordBug outcomes (235 examples×seeds fixed, 218 broken, net +17) versus 23% for
  DistilBERT AT-10.

## Hypothesis 2 — too little capacity to fit 10% hard examples without losing clean accuracy

**Not supported by the existing results (inconclusive).**

- For: AT costs the BiLSTM (2.0 M parameters) clean accuracy in proportion to the ratio, −0.9 /
  −1.9* / −2.4* pp at 2.5 / 5 / 10%, and costs DistilBERT (67.0 M) at most −0.5 pp (n.s.).
- Against:
  - Only two architectures, and size is confounded with pretraining and tokenization; nothing
    here separates them.
  - No sign the BiLSTM fails to fit the AT data: its training loss at the selected checkpoint is
    0.92× the clean model's at AT-10 (1.08× at AT-2.5, 1.07× at AT-5; DistilBERT 0.70–0.93×).
  - It did learn the clean model's weaknesses: AT-10 halves the transfer of the clean BiLSTM's
    adversarial examples (below).
- A competing explanation the data cannot rule out: label noise. About 1,379 of each AT pool's
  6,698 examples (20.6%) are expected to be mislabelled (TextFooler half × 41% label-changing),
  and a non-pretrained model may be hurt more by noisy labels than a pretrained one.

## Defenses error analysis (Phase 5)

1. **Static AT closes the clean model's holes; the adaptive attack finds new ones.** Replaying the
   clean model's successful adversarial examples (pooled over seeds, the three TextAttack
   attacks): a clean model of another seed is still fooled by 41–44% (BiLSTM) and 61–66%
   (DistilBERT); AT-10 by 21–29% (BiLSTM) and 30–46% (DistilBERT, seed 42 only). EDA-10 (35–38%)
   and BT-10 (40%) stay near the BiLSTM control. Yet the adaptive re-attack still succeeds on
   91% (DistilBERT AT-10) and 96% (BiLSTM AT-10) of correctly classified examples with TextFooler.
2. **AT makes successful attacks costlier only for DistilBERT.** DistilBERT AT-10 vs clean:
   DeepWordBug +5.0 pp words perturbed, +4.4 queries, similarity −0.06; TextFooler +3.9 pp,
   +23 queries (+30%), −0.03. BiLSTM AT-10: all within ±2 pp, ±4 queries, ±0.01.
3. **Net gains hide churn.** DistilBERT AT-10 under PWWS: 114 fixed, 40 broken (net +74); under
   back-translation 52 fixed, 100 broken (net −48). Clean accuracy: 158 fixed, 184 broken.
4. **AT data label noise:** expected 1,379 mislabelled examples per pool (all from TextFooler;
   DeepWordBug preserved the label in 33/33 labels).

Transfer limits: DistilBERT defended checkpoints other than AT-10 seed 42 are not local (Kaggle
outputs), so their rows are `skipped`; the DistilBERT control is the clean seed-42 model on the
seed-44 clean model's examples.
