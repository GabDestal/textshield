# Sentence-level attack: back-translation paraphrases

Complements the character-level (DeepWordBug) and word-level (TextFooler, PWWS) TextAttack
recipes with a sentence-level attack of our own. Implemented in `src/backtranslation.py`
(candidate generation) and `src/attacks.py` (the attack); settings in `configs/attacks.yaml`.

## Threat model

Black-box, decision-based: the attacker sees only the predicted label of each candidate. It
cannot optimise against the model (no scores, no gradients). It only picks among a fixed pool of
paraphrases. This makes it the weakest attack of the four, but the most natural one: every
candidate is fluent text written by an MT system, not a typo or a synonym swap.

## 1. Candidate generation (once, model-independent)

For every example of the attack subset (500, `data.split_seed`):

1. **Detokenize** the SST-2 text into natural English before translation: `it 's` → `it's`,
   `do n't` → `don't`, no space before `, . ! ? ; :`, capitalise the first letter. MarianMT was
   trained on natural text, and PTB-style input degrades its output.
2. **Translate** en → pivot → en with Helsinki-NLP MarianMT (`opus-mt-en-{fr,de}` and
   `opus-mt-{fr,de}-en`):
   - 2 pivots (fr, de);
   - deterministic beam search: `num_beams=6`, the 3 best hypotheses per hop.
   - *Changed from the first design (diverse beam search, 3 groups):* in transformers >= 4.56,
     group beam search was moved to a Hub repository and needs `trust_remote_code=True`, i.e.
     running unpinned downloaded code. Plain beam search needs none, and diversity still comes
     from 2 pivots x 3 forward x 3 backward hypotheses.

   That gives up to 2 × 3 × 3 = 18 candidates per example. Exact duplicates and the original
   itself are removed.
3. **Re-tokenize** every candidate into SST-2 format: lowercase, clitics and punctuation split
   (the inverse of step 1). Steps 1 and 3 use NLTK's Treebank detokenizer/tokenizer, the
   conventions SST-2 was tokenized with. Without this, a flip could come from `it's` vs `it 's` alone. That
   would be a formatting attack on TF-IDF/BiLSTM vocabularies, not a paraphrase attack.
   - Control: report how often `retok(detok(x)) == x` on the subset. It should be about 100%;
     any gap is noise that the attack would otherwise get credit for. Measured: 498/500 (the
     two misses: `ol'` and a doubled final `. .`).
4. **Score similarity** of each candidate to the original, with the reporting model of
   `configs/attacks.yaml` (`all-mpnet-base-v2` cosine).
5. **Cache** everything to `data/processed/sst2/backtranslation_candidates.parquet`
   (subset_idx, pivot, beam ranks, pivot text, raw and re-tokenized text, similarity), with a
   manifest (`backtranslation_candidates.json`) of model revisions, generation parameters and
   pool statistics. The cache is **committed**: beam search and similarity scores are not
   bit-identical across CPU/GPU, and every attack run pins the pool's hash.

Command: `python -m src.backtranslation --dataset sst2` (refuses to overwrite without `--force`).

Why generate once:

- **Same pool for every model and seed.** Every model faces exactly the same candidates, so the
  comparison is paired, per example, which is what McNemar needs in Phase 4.
- **Cheap to rerun.** The attack itself becomes plain classification of at most 18 texts per
  example, and runs on CPU.
- **Low generation cost.** Marian is ~75M parameters. 500 examples × 2 pivots × 4 decoding
  passes takes a few minutes on a T4.

## 2. Attack (per model, seed)

For each example the model classifies correctly (wrong ones are `skipped`, as in TextAttack):

1. Keep the candidates with similarity ≥ τ.
2. Classify them. Queries = 1 (the original, as TextAttack counts it) + the kept candidates,
   so at most 19, far below the shared `query_budget`.
3. **Successful** if at least one kept candidate is predicted ≠ gold label. Among the flipping
   candidates, report the one with the highest similarity (the most faithful adversarial
   example).
4. **Failed** otherwise. Examples with no candidate above τ are also failed, counted separately
   as `n_no_candidate`: the attack had nothing valid to try.

Every candidate, kept or not, is also classified outside the attacker's query count, to record
`max_flip_similarity`: the similarity of the most similar misclassified candidate. An example is
a success at threshold t iff `max_flip_similarity >= t`, which gives the ASR-vs-tau curve of
section 3 from a single run (`tau_curve` in `metrics.json`).

Output uses the same schema as the TextAttack runs:

- `examples.csv` and `metrics.json` under `results/attacks/<model>/backtranslation/<seed>/`;
- `src.evaluation.attack_metrics` unchanged, so the robustness table gets a fourth column;
- `% words perturbed` uses word-level edit distance, not position-wise difference, because
  paraphrases change length and word order. It can exceed 100% for long rewrites of short
  sentences.
- extra columns `n_candidates`, `n_kept`, `max_flip_similarity`, `pivot`; extra metrics
  `n_no_candidate`, `candidates_per_example_mean`, `tau_curve`.

The same resume, time-limit and `run.json` checks as `src/attacks.py` apply. The run definition
includes the candidate-pool hash and τ.

Command: `python -m src.attacks --config configs/<model>.yaml --attacks backtranslation`. It is
not in the configs' `attack.recipes`: changing them would change every finished training run's
stored config.

## 3. The threshold τ: similarity is not label preservation

The success rule is "label flips **and** similarity ≥ τ". The second condition is meant to
ensure the meaning, and so the gold label, is unchanged. Our own check shows this is only a
proxy. With `all-mpnet-base-v2`:

- `a great movie .` vs `a grfat movie .` (typo): **0.51**
- `a great movie .` vs `an awful movie .` (polarity flip): **0.64**

Sentence encoders are sensitive to surface form and nearly blind to polarity. So:

1. **Calibrate τ by hand.** Draw 100 random candidates across the similarity range. Annotate
   "sentiment preserved?" without seeing model predictions. Choose the smallest τ for which
   ≥ 90% of candidates above it preserve the label. Default before calibration: τ = 0.80.

   **Result (2026-12-08, `results/labelling/sst2_seed42/`, rule pre-registered in
   `configs/attacks.yaml`):**

   | Bin | [0.70, 0.80) | [0.80, 0.85) | [0.85, 0.90) | [0.90, 0.95) | [0.95, 1.0] |
   |---|---|---|---|---|---|
   | Preserved | 19/20 | 18/20 | 20/20 | 19/20 | 20/20 |

   Every bin passes, so **τ = 0.70**. Two caveats:
   - 0.70 is the lowest edge that was calibrated, so it is a floor set by the design, not an
     estimated boundary. Candidates below 0.70 were never labelled or used.
   - [0.80, 0.85) passes at exactly 18/20. With 20 rows per bin, a binomial 95% CI on 18/20 is
     about [0.68, 0.99], so the rule cannot separate 90% from, say, 80% preservation.

   Preservation does not fall with similarity in this range (5 failures out of 100, spread
   across bins). The τ = 0.80 runs are archived in
   `results/_archive/backtranslation_tau0.80/`.
2. **Report ASR as a curve over τ** (0.70 to 0.95), not one number, so conclusions don't hinge
   on τ.
3. **Audit every successful attack** in the error-analysis export: a flip caused by a genuine
   meaning change (e.g. a lost negation in translation) is a *label-changing* paraphrase, not an
   adversarial example.

## 4. Expected limitations

- **Few distinct candidates.** Short SST-2 sentences often come back unchanged or nearly so.
  `n_no_candidate` and the mean number of distinct candidates per example will show this.
- **Lost negation.** MT can drop or move negation. This is the label-changing case in
  section 3, and is why the manual audit is needed.
- **Fewer queries, so a lower ASR than TextFooler.** That is a property of a fluent,
  query-cheap attack, not a weakness of the models.

## 5. Implementation

- `src/backtranslation.py`: `detokenize` / `retokenize`, `generate_candidates` with an injectable
  translator (tests use a stub), `MarianTranslator`, the cache CLI.
- `src/attacks.py`: `backtranslation_record` (one example), `tau_curve`, and the shared
  resumable loop, which takes either a TextAttack recipe or this attack per example.
- `configs/attacks.yaml`: recipe `backtranslation` (`textattack_recipe: null`) and the
  `backtranslation:` section (pivots, model templates, beams, tau, tau grid).
- Baselines run locally on CPU; transformers on Kaggle (`notebooks/kaggle_attacks.ipynb`,
  `ATTACKS = ["backtranslation"]`).
