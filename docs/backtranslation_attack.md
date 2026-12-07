# Sentence-level attack: back-translation paraphrases (design, not yet run)

Complements the character-level (DeepWordBug) and word-level (TextFooler, PWWS) TextAttack
recipes with a sentence-level attack of our own. To be implemented and run on Colab after the
transformer runs. Nothing here is a result yet.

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
   - deterministic diverse beam search: `num_beams=6`, `num_beam_groups=3`, `diversity_penalty=0.5`;
   - 3 hypotheses per hop.

   That gives up to 2 × 3 × 3 = 18 candidates per example. Exact duplicates and the original
   itself are removed.
3. **Re-tokenize** every candidate into SST-2 format: lowercase, clitics and punctuation split
   (the inverse of step 1). Without this, a flip could come from `it's` vs `it 's` alone. That
   would be a formatting attack on TF-IDF/BiLSTM vocabularies, not a paraphrase attack.
   - Control: report how often `retok(detok(x)) == x` on the subset. It should be about 100%;
     any gap is noise that the attack would otherwise get credit for.
4. **Score similarity** of each candidate to the original, with the reporting model of
   `configs/attacks.yaml` (`all-mpnet-base-v2` cosine).
5. **Cache** everything to `data/processed/sst2/backtranslation_candidates.parquet`
   (subset_idx, pivot, beam ranks, text, similarity), with a manifest of model revisions and
   generation parameters.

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
2. Classify them all. Each candidate counts as one query, so at most 18, far below the shared
   `query_budget`.
3. **Successful** if at least one kept candidate is predicted ≠ gold label. Among the flipping
   candidates, report the one with the highest similarity (the most faithful adversarial
   example).
4. **Failed** otherwise. Examples with no candidate above τ are also failed, counted separately
   as `n_no_candidate`: the attack had nothing valid to try.

Output uses the same schema as the TextAttack runs:

- `examples.csv` and `metrics.json` under `results/attacks/<model>/backtranslation/<seed>/`;
- `src.evaluation.attack_metrics` unchanged, so the robustness table gets a fourth column;
- `% words perturbed` uses word-level edit distance, not position-wise difference, because
  paraphrases change length and word order.

The same resume, time-limit and `run.json` checks as `src/attacks.py` apply. The run definition
includes the candidate-cache hash and τ.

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

## 5. Implementation plan

- `src/backtranslation.py`:
  - `detokenize`, `retokenize` (unit-tested round trip on the attack subset);
  - `generate_candidates(subset, translator)` with an injectable translator, so tests use a
    stub instead of MarianMT;
  - a CLI that writes the cache.
- `src/attacks.py`: a `backtranslation` recipe branch reading the cache. It writes the same
  records, with `num_queries` = candidates classified.
- `configs/attacks.yaml`: a `backtranslation:` section for:
  - pivots and the 4 model names;
  - beam settings and τ;
  - the τ grid for the curve.
- Colab: generation cell (GPU), then attacks for all 4 models.
