# Archived: BiLSTM on SST-2 v2 splits, early-stopping patience 4 (superseded)

Same data (manifest v2) and hyperparameters as the current `results/bilstm_sst2/`, except
`early_stopping_patience: 4` instead of 6. Superseded because patience 4 was too short for an
872-sentence val set (1 sentence = 0.11 pp): seed 43 stopped at epoch 1.5 (test 80.72 vs
82.92 / 84.18 for seeds 42 / 44), inflating the seed std (82.61 ± 1.75).
Kept for the report as the patience ablation point.
