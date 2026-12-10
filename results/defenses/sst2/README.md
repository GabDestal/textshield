# Defense report — SST-2, final (Kaggle v1 + v2 + laptop BiLSTM attacks)

All 10 defended models (DistilBERT and BiLSTM × AT-2.5, AT-5, AT-10, EDA-10, BT-10), 3 seeds
each, against the clean model of the same architecture and seed, on the clean test set (1,821) and
under the 4 attacks on the fixed 500-example attack subset. 50 comparisons, none missing.
Supersedes `results/defenses/sst2_partial_v1/` (kept as is): the DistilBERT 10% rows are the same
runs, but Holm now corrects over 50 comparisons instead of 15, so adjusted p-values are larger.

Reproduce: `python -m src.evaluation --defense-report results/defenses/sst2`
(statistics settings in `configs/defenses.yaml`).

Sources:
- DistilBERT AT-10 / EDA-10 / BT-10: Kaggle v1, `results/defenses/_logs/kaggle_v1_distilbert_10pct_20261209.log`.
- DistilBERT AT-5 / AT-2.5 (training + attacks) and all BiLSTM training: Kaggle v2 (`VERSION = 2`).
  The v2 output archive has no run log; each run's `metrics.json` / `run.json` records config,
  hardware, versions and input hashes.
- BiLSTM attacks (15 models × 4 attacks, laptop CPU, one process):
  `results/attacks/_logs/laptop_bilstm_defenses_20261210.log`.

**Pool hash note (BiLSTM defenses).** The 15 BiLSTM runs record `adversarial_sha256` =
`c3e8…` / `6058…` / `38ac…`, while the pool manifests pin the bytes in the repo. Kaggle v2
checked out the pools from commit 19d6d4d, before `.gitattributes` disabled line-ending
conversion, so it read a line-ending-converted copy. Both copies parse to identical DataFrames
(all 18 pool and EDA CSVs checked), so the models trained on exactly the shipped rows; only the
file bytes differ. Every run's `train_clean_sha256`, val and test hashes match the clean models,
and every attack run uses the same attack subset (`ca6dc1fd…`).

## Columns

| Column | Meaning |
|---|---|
| Clean model acc, Defended acc | Seed-averaged accuracy. The `clean` row uses all 1,821 test sentences; the attack rows use accuracy under attack on the 500-example subset (correct if the attack failed). |
| Δ | Defended − clean, in percentage points. CI and p from a paired bootstrap on seed-averaged per-example correctness (10,000 resamples), Holm-corrected over all 50 rows; `*` = significant at α = 0.05. The smallest attainable p is 2/10,001 ≈ 0.0002, so 50 × 0.0002 = 0.01 after Holm. |
| McNemar k/3 | Secondary, not a gate: seeds where the per-seed McNemar test gives p < 0.05 in the same direction as Δ. |
| ASR, Valid ASR | Seed means, clean → defended. Descriptive, not tested (ASR's denominator differs between the two models, so it has no paired form). Valid ASR = ASR × the attack's label-preservation rate from the seed-42 labels (DeepWordBug 33/33, PWWS 26/33, TextFooler 20/34); back-translation has no rate. |

| Model | Defense | Metric | Clean model acc (%) | Defended acc (%) | Δ pp [95% CI] | p (Holm) | McNemar k/3 | ASR (%) | Valid ASR (%) |
|---|---|---|---|---|---|---|---|---|---|
| DistilBERT | AT2.5 | clean | 91.9 | 91.7 | -0.3 [-0.9, +0.3] | 1 | 0/3 | — → — | — → — |
| DistilBERT | AT2.5 | deepwordbug | 17.0 | 14.9 | -2.1 [-4.1, -0.1] | 1 | 2/3 | 81.6 → 83.8 | 81.6 → 83.8 |
| DistilBERT | AT2.5 | textfooler | 4.7 | 6.1 | +1.4 [+0.5, +2.3] | 0.08 | 1/3 | 94.9 → 93.4 | 55.9 → 54.9 |
| DistilBERT | AT2.5 | pwws | 12.4 | 15.0 | +2.6 [+1.4, +3.9] | 0.01 * | 2/3 | 86.6 → 83.6 | 68.2 → 65.9 |
| DistilBERT | AT2.5 | backtranslation | 80.0 | 78.2 | -1.8 [-3.3, -0.3] | 0.569 | 1/3 | 13.5 → 14.7 | — → — |
| DistilBERT | AT5 | clean | 91.9 | 91.6 | -0.3 [-1.1, +0.4] | 1 | 0/3 | — → — | — → — |
| DistilBERT | AT5 | deepwordbug | 17.0 | 16.9 | -0.1 [-2.8, +2.7] | 1 | 0/3 | 81.6 → 81.5 | 81.6 → 81.5 |
| DistilBERT | AT5 | textfooler | 4.7 | 7.3 | +2.7 [+1.3, +4.1] | 0.01 * | 3/3 | 94.9 → 92.0 | 55.9 → 54.1 |
| DistilBERT | AT5 | pwws | 12.4 | 16.9 | +4.5 [+2.7, +6.4] | 0.01 * | 3/3 | 86.6 → 81.5 | 68.2 → 64.2 |
| DistilBERT | AT5 | backtranslation | 80.0 | 78.1 | -1.9 [-3.7, +0.0] | 1 | 0/3 | 13.5 → 14.6 | — → — |
| DistilBERT | AT10 | clean | 91.9 | 91.5 | -0.5 [-1.2, +0.3] | 1 | 0/3 | — → — | — → — |
| DistilBERT | AT10 | deepwordbug | 17.0 | 19.5 | +2.5 [-0.7, +5.7] | 1 | 1/3 | 81.6 → 78.6 | 81.6 → 78.6 |
| DistilBERT | AT10 | textfooler | 4.7 | 8.1 | +3.4 [+2.0, +4.9] | 0.01 * | 3/3 | 94.9 → 91.1 | 55.9 → 53.6 |
| DistilBERT | AT10 | pwws | 12.4 | 17.3 | +4.9 [+2.9, +6.9] | 0.01 * | 3/3 | 86.6 → 80.9 | 68.2 → 63.8 |
| DistilBERT | AT10 | backtranslation | 80.0 | 76.8 | -3.2 [-5.1, -1.3] | 0.0164 * | 2/3 | 13.5 → 15.5 | — → — |
| DistilBERT | EDA10 | clean | 91.9 | 92.3 | +0.4 [-0.2, +1.0] | 1 | 0/3 | — → — | — → — |
| DistilBERT | EDA10 | deepwordbug | 17.0 | 13.2 | -3.8 [-5.2, -2.4] | 0.01 * | 2/3 | 81.6 → 85.8 | 81.6 → 85.8 |
| DistilBERT | EDA10 | textfooler | 4.7 | 3.6 | -1.1 [-1.9, -0.3] | 0.304 | 1/3 | 94.9 → 96.1 | 55.9 → 56.5 |
| DistilBERT | EDA10 | pwws | 12.4 | 12.7 | +0.3 [-0.7, +1.4] | 1 | 0/3 | 86.6 → 86.3 | 68.2 → 68.0 |
| DistilBERT | EDA10 | backtranslation | 80.0 | 78.9 | -1.1 [-2.6, +0.5] | 1 | 0/3 | 13.5 → 15.1 | — → — |
| DistilBERT | BT10 | clean | 91.9 | 92.2 | +0.3 [-0.3, +0.9] | 1 | 0/3 | — → — | — → — |
| DistilBERT | BT10 | deepwordbug | 17.0 | 13.1 | -3.9 [-5.5, -2.3] | 0.01 * | 1/3 | 81.6 → 85.8 | 81.6 → 85.8 |
| DistilBERT | BT10 | textfooler | 4.7 | 3.9 | -0.8 [-1.7, +0.0] | 1 | 1/3 | 94.9 → 95.8 | 55.9 → 56.4 |
| DistilBERT | BT10 | pwws | 12.4 | 12.7 | +0.3 [-0.7, +1.3] | 1 | 1/3 | 86.6 → 86.3 | 68.2 → 68.0 |
| DistilBERT | BT10 | backtranslation | 80.0 | 79.3 | -0.7 [-2.3, +0.9] | 1 | 0/3 | 13.5 → 14.4 | — → — |
| BiLSTM | AT2.5 | clean | 83.3 | 82.4 | -0.9 [-2.0, +0.1] | 1 | 0/3 | — → — | — → — |
| BiLSTM | AT2.5 | deepwordbug | 20.2 | 21.9 | +1.7 [-1.6, +5.0] | 1 | 0/3 | 75.5 → 73.6 | 75.5 → 73.6 |
| BiLSTM | AT2.5 | textfooler | 2.9 | 3.5 | +0.6 [-0.1, +1.3] | 1 | 0/3 | 96.5 → 95.8 | 56.8 → 56.4 |
| BiLSTM | AT2.5 | pwws | 7.1 | 8.6 | +1.5 [+0.2, +2.9] | 0.891 | 1/3 | 91.4 → 89.6 | 72.0 → 70.6 |
| BiLSTM | AT2.5 | backtranslation | 62.4 | 59.9 | -2.5 [-4.9, +0.0] | 1 | 1/3 | 24.2 → 27.4 | — → — |
| BiLSTM | AT5 | clean | 83.3 | 81.4 | -1.9 [-3.0, -0.8] | 0.01 * | 2/3 | — → — | — → — |
| BiLSTM | AT5 | deepwordbug | 20.2 | 19.3 | -0.9 [-4.1, +2.5] | 1 | 0/3 | 75.5 → 76.0 | 75.5 → 76.0 |
| BiLSTM | AT5 | textfooler | 2.9 | 3.1 | +0.3 [-0.5, +1.1] | 1 | 0/3 | 96.5 → 96.1 | 56.8 → 56.5 |
| BiLSTM | AT5 | pwws | 7.1 | 9.0 | +1.9 [+0.5, +3.5] | 0.437 | 0/3 | 91.4 → 88.8 | 72.0 → 70.0 |
| BiLSTM | AT5 | backtranslation | 62.4 | 59.5 | -2.9 [-5.3, -0.3] | 0.954 | 1/3 | 24.2 → 26.0 | — → — |
| BiLSTM | AT10 | clean | 83.3 | 80.9 | -2.4 [-3.6, -1.3] | 0.01 * | 2/3 | — → — | — → — |
| BiLSTM | AT10 | deepwordbug | 20.2 | 21.3 | +1.1 [-2.3, +4.5] | 1 | 0/3 | 75.5 → 73.3 | 75.5 → 73.3 |
| BiLSTM | AT10 | textfooler | 2.9 | 3.6 | +0.7 [-0.1, +1.5] | 1 | 1/3 | 96.5 → 95.5 | 56.8 → 56.2 |
| BiLSTM | AT10 | pwws | 7.1 | 8.8 | +1.7 [+0.2, +3.3] | 0.854 | 1/3 | 91.4 → 89.0 | 72.0 → 70.1 |
| BiLSTM | AT10 | backtranslation | 62.4 | 58.4 | -4.0 [-6.7, -1.3] | 0.156 | 1/3 | 24.2 → 27.1 | — → — |
| BiLSTM | EDA10 | clean | 83.3 | 83.2 | -0.1 [-1.1, +0.8] | 1 | 0/3 | — → — | — → — |
| BiLSTM | EDA10 | deepwordbug | 20.2 | 18.0 | -2.2 [-4.7, +0.3] | 1 | 1/3 | 75.5 → 78.3 | 75.5 → 78.3 |
| BiLSTM | EDA10 | textfooler | 2.9 | 3.0 | +0.1 [-0.4, +0.7] | 1 | 0/3 | 96.5 → 96.4 | 56.8 → 56.7 |
| BiLSTM | EDA10 | pwws | 7.1 | 7.6 | +0.5 [-0.5, +1.7] | 1 | 0/3 | 91.4 → 90.8 | 72.0 → 71.6 |
| BiLSTM | EDA10 | backtranslation | 62.4 | 62.3 | -0.1 [-2.2, +2.2] | 1 | 0/3 | 24.2 → 25.0 | — → — |
| BiLSTM | BT10 | clean | 83.3 | 82.4 | -0.9 [-1.9, +0.1] | 1 | 1/3 | — → — | — → — |
| BiLSTM | BT10 | deepwordbug | 20.2 | 18.0 | -2.2 [-4.1, -0.3] | 0.891 | 1/3 | 75.5 → 78.0 | 75.5 → 78.0 |
| BiLSTM | BT10 | textfooler | 2.9 | 2.7 | -0.2 [-0.7, +0.3] | 1 | 0/3 | 96.5 → 96.7 | 56.8 → 56.9 |
| BiLSTM | BT10 | pwws | 7.1 | 7.3 | +0.3 [-0.8, +1.3] | 1 | 0/3 | 91.4 → 91.0 | 72.0 → 71.7 |
| BiLSTM | BT10 | backtranslation | 62.4 | 63.7 | +1.3 [-1.1, +3.7] | 1 | 0/3 | 24.2 → 22.2 | — → — |

## Reading

Significant rows (Holm, α = 0.05): 10 of 50 (8 DistilBERT, 2 BiLSTM).

**DistilBERT — adversarial training, ratio ablation (2.5 → 5 → 10%).**
- Robustness to the word-level attacks grows with the share of adversarial examples:
  TextFooler +1.4 (n.s.) → +2.7* → +3.4*, PWWS +2.6* → +4.5* → +4.9* pp. AT-5 already gets most of
  AT-10's gain. PWWS is not in the training pool (only DeepWordBug and TextFooler are), so its gain is transfer.
- The gains are small in absolute terms: TextFooler still breaks about 91-93% of correctly
  classified examples, and the valid ASR drops by only about 2 pp.
- No significant gain against DeepWordBug at any ratio, even though it is half of the pool.
- The cost is paid against back-translation: −1.8 → −1.9 → −3.2* pp; only AT-10 is significant.
- Clean accuracy is unchanged at every ratio (all CIs cover 0, within 1.2 pp).

**DistilBERT — augmentation (EDA-10, BT-10).** No robustness gain against any attack; both lower
accuracy under DeepWordBug by about 4 pp (significant). Unchanged from the v1 reading.

**BiLSTM — no defense gives a significant robustness gain.**
- Adversarial training costs clean accuracy: AT-5 −1.9*, AT-10 −2.4* pp (AT-2.5 −0.9, n.s.), the
  only significant BiLSTM rows. The same data costs DistilBERT nothing.
- Its effect under attack is small and not significant after Holm: PWWS +1.5 to +1.9 pp
  (uncorrected CIs exclude 0, McNemar 0-1/3), TextFooler +0.3 to +0.7, DeepWordBug −0.9 to +1.7.
- EDA-10 and BT-10: no significant effect on anything; all |Δ| ≤ 2.2 pp.
- Hypotheses to check in the error analysis, not tested here: the BiLSTM's word vocabulary is
  fixed at training time, so DeepWordBug's typos become unknown tokens whatever the training data,
  and a smaller model has less spare capacity to fit 10% hard examples without losing clean accuracy.

**Overall.** Defenses at these ratios move accuracy under attack by at most 5 pp, against
attacks that break 75-97% of correctly classified examples. Adversarial training is the only
defense with a reliable gain, it is specific to word-level attacks, it needs the pretrained model
(model capacity/pretraining ablation), and it trades away a little paraphrase robustness.
