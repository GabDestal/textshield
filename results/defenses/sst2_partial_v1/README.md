# Defense report — PARTIAL (Kaggle v1 only)

**Partial, v1 only.** This report covers the three DistilBERT 10% defenses (AT-10, EDA-10, BT-10)
against clean DistilBERT, 3 seeds each. The BiLSTM defenses and the AT-5 / AT-2.5 ratio ablation
(Kaggle v2 and the laptop BiLSTM attacks) are not in it yet; `missing.txt` lists the 35 pending
comparisons. The final report will be written to a separate folder, `results/defenses/sst2/`,
so this one is kept as is.

**Holm caveat.** Holm is applied over the 15 comparisons available here. The final report
corrects over all 50, so its adjusted p-values will be equal or larger. The bootstrap p and the
CIs themselves will not change.

Reproduce: `python -m src.evaluation --defense-report results/defenses/sst2_partial_v1`
(statistics settings in `configs/defenses.yaml`).
Source run: `results/defenses/_logs/kaggle_v1_distilbert_10pct_20261209.log`.

## Columns

| Column | Meaning |
|---|---|
| Clean model acc, Defended acc | Seed-averaged accuracy. The `clean` row uses all 1,821 test sentences; the attack rows use accuracy under attack on the fixed 500-example attack subset (an example counts as correct if the attack failed). |
| Δ | Defended − clean, in percentage points. The CI and p come from a paired bootstrap on seed-averaged per-example correctness (10,000 resamples), Holm-corrected; `*` = significant at α = 0.05. The smallest attainable p is 2/10,001 ≈ 0.0002, so 15 × 0.0002 = 0.003 after Holm. |
| McNemar k/3 | Secondary, not a gate: the number of seeds where the per-seed McNemar test gives p < 0.05 in the same direction as Δ. |
| ASR, Valid ASR | Seed means, clean → defended. These are descriptive, not tested: ASR's denominator (correctly classified examples) differs between the two models, so it has no paired form. Valid ASR = ASR × the attack's label-preservation rate from the seed-42 labels (DeepWordBug 33/33, PWWS 26/33, TextFooler 20/34). Back-translation has no rate. |

| Defense | Metric | Clean model acc (%) | Defended acc (%) | Δ pp [95% CI] | p (Holm) | McNemar k/3 | ASR (%) | Valid ASR (%) |
|---|---|---|---|---|---|---|---|---|
| AT10 | clean | 91.9 | 91.5 | -0.5 [-1.2, +0.3] | 1 | 0/3 | — → — | — → — |
| AT10 | deepwordbug | 17.0 | 19.5 | +2.5 [-0.7, +5.7] | 1 | 1/3 | 81.6 → 78.6 | 81.6 → 78.6 |
| AT10 | textfooler | 4.7 | 8.1 | +3.4 [+2.0, +4.9] | 0.003 * | 3/3 | 94.9 → 91.1 | 55.9 → 53.6 |
| AT10 | pwws | 12.4 | 17.3 | +4.9 [+2.9, +6.9] | 0.003 * | 3/3 | 86.6 → 80.9 | 68.2 → 63.8 |
| AT10 | backtranslation | 80.0 | 76.8 | -3.2 [-5.1, -1.3] | 0.0044 * | 2/3 | 13.5 → 15.5 | — → — |
| BT10 | clean | 91.9 | 92.2 | +0.3 [-0.3, +0.9] | 1 | 0/3 | — → — | — → — |
| BT10 | deepwordbug | 17.0 | 13.1 | -3.9 [-5.5, -2.3] | 0.003 * | 1/3 | 81.6 → 85.8 | 81.6 → 85.8 |
| BT10 | textfooler | 4.7 | 3.9 | -0.8 [-1.7, +0.0] | 0.614 | 1/3 | 94.9 → 95.8 | 55.9 → 56.4 |
| BT10 | pwws | 12.4 | 12.7 | +0.3 [-0.7, +1.3] | 1 | 1/3 | 86.6 → 86.3 | 68.2 → 68.0 |
| BT10 | backtranslation | 80.0 | 79.3 | -0.7 [-2.3, +0.9] | 1 | 0/3 | 13.5 → 14.4 | — → — |
| EDA10 | clean | 91.9 | 92.3 | +0.4 [-0.2, +1.0] | 1 | 0/3 | — → — | — → — |
| EDA10 | deepwordbug | 17.0 | 13.2 | -3.8 [-5.2, -2.4] | 0.003 * | 2/3 | 81.6 → 85.8 | 81.6 → 85.8 |
| EDA10 | textfooler | 4.7 | 3.6 | -1.1 [-1.9, -0.3] | 0.08 | 1/3 | 94.9 → 96.1 | 55.9 → 56.5 |
| EDA10 | pwws | 12.4 | 12.7 | +0.3 [-0.7, +1.4] | 1 | 0/3 | 86.6 → 86.3 | 68.2 → 68.0 |
| EDA10 | backtranslation | 80.0 | 78.9 | -1.1 [-2.6, +0.5] | 1 | 0/3 | 13.5 → 15.1 | — → — |

## Reading (preliminary)

- **No defense changes clean accuracy.** Every CI covers 0, within about 1 pp.
- **Adversarial training helps against the word-level attacks:**
  - TextFooler: +3.4 pp, significant in 3/3 seeds.
  - PWWS: +4.9 pp, significant in 3/3 seeds. PWWS is not in the training data (only DeepWordBug and TextFooler are), so this is some transfer.
  - The gains are small in absolute terms: TextFooler still breaks about 91% of correctly classified examples.
  - DeepWordBug: +2.5 pp, not significant, even though DeepWordBug examples make up half of the AT data.
- **Adversarial training makes the model significantly *less* robust to back-translation:** −3.2 pp. Training on typo and synonym perturbations does not cover paraphrase. Back-translation is a weak, non-adaptive attack, though (see `docs/phase4_defenses.md`).
- **EDA and back-translation augmentation reduce DeepWordBug accuracy under attack by about 4 pp** (significant), and have no detectable effect on the other attacks. Augmenting with clean paraphrases or token edits doesn't buy robustness. With McNemar at 1/3 and 2/3, the DeepWordBug drop is less consistent per seed than the AT gains are.
