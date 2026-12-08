# Back-translation attack at the placeholder tau = 0.80 (archived)

These runs used `backtranslation.tau: 0.80`, a placeholder set before the manual calibration.
The pre-registered rule (`configs/attacks.yaml`) applied to `results/labelling/sst2_seed42/`
selected tau = 0.70 on 2026-12-08, so the attack was redone at 0.70 in `results/attacks/`.
Kept for reference: same candidate pool (sha256 928748ac...), subset, checkpoints and budget;
only tau differs. The ASR-vs-tau curve in each `metrics.json` covers both values.
