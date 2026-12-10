# TextShield — Adversarial Robustness for Text Classification

## Overview
Text classifiers that reach 90%+ accuracy can be flipped by edits a human barely notices: a typo,
a synonym, a paraphrase. TextShield measures how badly, and whether common defenses help, on
SST-2 binary sentiment. Four models of increasing capacity and pretraining (TF-IDF + logistic
regression, a BiLSTM trained from scratch, DistilBERT, RoBERTa-base) face four attacks at three
granularities: character level (DeepWordBug), word level (TextFooler, PWWS) and sentence level
(back-translation paraphrases, a custom attack with a manually calibrated similarity threshold).

Every attack runs on the same fixed 500-example test subset with the same query budget (2,000),
for 3 training seeds. Because an "adversarial example" that changes the meaning is not an error
of the model, 100 successful attacks were labelled by hand: TextFooler keeps the label in only
59% of them, PWWS 79%, DeepWordBug 100%. Every ASR is therefore reported next to a **valid ASR**
(ASR × label-preservation rate).

Defenses: adversarial training (AT, 2.5 / 5 / 10% extra adversarial examples), EDA and
back-translation augmentation (10%), for DistilBERT and the BiLSTM, compared with the clean
models by paired bootstrap (Holm-corrected over 50 comparisons) and per-seed McNemar tests.

**Key findings:**
- Pretrained transformers are more accurate *and* somewhat harder to attack at word level, but
  every model loses most of its accuracy: TextFooler leaves 3–8% accuracy on every model.
- AT helps DistilBERT against word-level attacks (TextFooler +3.4 pp, PWWS +4.9 pp at 10%,
  mostly reached at 5%), at no clean-accuracy cost, but costs 3.2 pp against back-translation.
  For the BiLSTM no defense gives a significant gain, and AT costs up to 2.4 pp of clean accuracy.
- Static AT closes the clean model's own holes (its adversarial examples transfer about half as
  often) while an adaptive re-attack finds new ones: robustness gains stay small.

## Installation
**Prerequisites:** Python 3.10, CUDA (optional, for GPU training)

```bash
git clone https://github.com/<your-username>/textshield.git
cd textshield
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
SST-2 (binary sentiment), from the Hugging Face hub; manifest in `data/processed/sst2/manifest.json`.

| Split | Examples | Negative | Positive | Source |
|---|---|---|---|---|
| Train | 66,977 | 29,647 | 37,330 | GLUE train (phrase level), `stanfordnlp/sst2` |
| Validation | 872 | 428 | 444 | GLUE validation; model selection only |
| Test | 1,821 | 912 | 909 | labelled sentence-level test, `SetFit/sst2`; all reported numbers |
| Attack subset | 500 | 241 | 259 | fixed random test subset, same for every model and attack |

Preprocessing removes 371 duplicate train texts and 1 train text that appears in the test set
(leakage); PTB bracket tokens are mapped back to brackets.

```bash
python data/scripts/download_data.py
python -m src.preprocessing --datasets sst2
```

## Model Architecture
| Model | Parameters | Setup |
|---|---|---|
| TF-IDF + LR | 0.05 M | word 1–2-grams, 50k features, C = 10 |
| BiLSTM | 1.98 M | 1 layer, 128-d embeddings trained from scratch, word vocabulary from train (min freq 2) |
| DistilBERT | 66.96 M | `distilbert-base-uncased`, 3 epochs, lr 2e-5, batch 32, max length 128 |
| RoBERTa-base | 124.65 M | `roberta-base`, same schedule |

All hyperparameters are in `configs/*.yaml`; selection on the validation set with early stopping.

## Training
```bash
python -m src.training --config configs/distilbert_sst2.yaml --seed 42
python -m src.training --config configs/distilbert_sst2_at10.yaml --seed 42   # a defended model
```
Transformers were trained on a Kaggle T4 (`notebooks/kaggle_train.ipynb`, `kaggle_defenses.ipynb`),
the baselines on a laptop CPU.

## Evaluation
**Metrics:** clean accuracy and macro-F1 (test set); accuracy under attack, attack success rate
(ASR = successful / attacked), valid ASR, % words perturbed, queries, sentence-embedding similarity
(`all-mpnet-base-v2`) on the attack subset. Significance: paired bootstrap 95% CIs (10,000
resamples), Holm correction, per-seed McNemar. 3 seeds (42, 43, 44) everywhere.

```bash
python -m src.attacks --config configs/distilbert_sst2.yaml        # attack runs
python -m src.evaluation                                            # robustness table
python -m src.evaluation --defense-report results/defenses/sst2     # defenses vs clean
python -m src.analysis                                              # Phase 5 analysis
python -m src.report                                                # figures + report/numbers.md
```

**Clean models** (test set, mean ± std over 3 seeds):

| Model | Parameters | Test accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| TF-IDF + LR | 0.05 M | 82.1 ± 0.0 | 82.1 ± 0.0 |
| BiLSTM | 1.98 M | 83.3 ± 0.8 | 83.3 ± 0.8 |
| DistilBERT | 66.96 M | 91.9 ± 0.4 | 91.9 ± 0.4 |
| RoBERTa-base | 124.65 M | 95.5 ± 0.5 | 95.5 ± 0.5 |

**Robustness** (attack subset, seed means): accuracy under attack (%) / ASR (%) / valid ASR (%).
Back-translation has no label-preservation rate (its labels calibrate τ = 0.70), so no valid ASR.

| Model | DeepWordBug | TextFooler | PWWS | Back-transl. |
|---|---|---|---|---|
| TF-IDF + LR | 15.7 / 81 / 81 | 2.6 / 97 / 57 | 6.8 / 92 / 72 | 61.6 / 25 / — |
| BiLSTM | 20.2 / 75 / 75 | 2.9 / 97 / 57 | 7.1 / 91 / 72 | 62.4 / 24 / — |
| DistilBERT | 17.0 / 82 / 82 | 4.7 / 95 / 56 | 12.4 / 87 / 68 | 80.0 / 13 / — |
| RoBERTa-base | 14.9 / 84 / 84 | 7.5 / 92 / 54 | 17.3 / 82 / 64 | 82.5 / 14 / — |

**Defenses** (defended − clean accuracy, pp; `*` = Holm-significant over 50 comparisons):

| Defended | Clean | DeepWordBug | TextFooler | PWWS | Back-transl. |
|---|---|---|---|---|---|
| DistilBERT AT-2.5 | −0.3 | −2.1 | +1.4 | +2.6* | −1.8 |
| DistilBERT AT-5 | −0.3 | −0.1 | +2.7* | +4.5* | −1.9 |
| DistilBERT AT-10 | −0.5 | +2.5 | +3.4* | +4.9* | −3.2* |
| DistilBERT EDA-10 | +0.4 | −3.8* | −1.1 | +0.3 | −1.1 |
| DistilBERT BT-10 | +0.3 | −3.9* | −0.8 | +0.3 | −0.7 |
| BiLSTM AT-2.5 | −0.9 | +1.7 | +0.6 | +1.5 | −2.5 |
| BiLSTM AT-5 | −1.9* | −0.9 | +0.3 | +1.9 | −2.9 |
| BiLSTM AT-10 | −2.4* | +1.1 | +0.7 | +1.7 | −4.0 |
| BiLSTM EDA-10 | −0.1 | −2.2 | +0.1 | +0.5 | −0.1 |
| BiLSTM BT-10 | −0.9 | −2.2 | −0.2 | +0.3 | +1.3 |

**Error analysis** (`results/labelling/sst2_seed42/`, `results/analysis/sst2/README.md`):
- Of 100 labelled successful attacks, 79 keep the label. TextFooler's failures are mostly semantic
  drift (14/34) and antonym-like swaps (4/34); DeepWordBug's are all label-preserving typos.
- About 20.6% of each AT pool (1,379 of 6,698) is expected to be mislabelled (TextFooler half).
- Replayed on AT-10, the clean model's adversarial examples fool 21–29% (BiLSTM) and 30–46%
  (DistilBERT) of examples, vs 41–44% and 61–66% for a clean model of another seed; the adaptive
  re-attack still succeeds on 91–96% of examples with TextFooler.
- BiLSTM hypotheses: DeepWordBug's typos become `<unk>` for 94% of perturbed words (91% after
  AT-10) while DistilBERT splits them into ~2.8 subwords, but this does not explain the
  BiLSTM–DistilBERT gap, which is at word level. The capacity hypothesis is not supported by the
  existing results (size is confounded with pretraining; no sign of underfitting the AT data).

Every final number, with its source file: [`report/numbers.md`](report/numbers.md). Figures:
`report/figures/` (robustness table, valid ASR, AT-ratio curve, τ curve, error types, defense Δ).

## Demo
The demo compares clean DistilBERT with DistilBERT adversarially trained on 10% extra data (AT-10), side by side.
- **Prediction:** each model shows its label, confidence and inference time.
- **Live attack:** one click runs DeepWordBug or TextFooler against each model. The attacks use the same recipe and query budget as the robustness tables.
- **Highlighting:** the changed words are highlighted.
- **Transfer:** each column also shows whether that model's adversarial text fools the other model.
- **Example inputs:** taken from the attack subset, with their seed-42 batch outcomes noted in `configs/demo.yaml`.

The demo needs the seed-42 checkpoints of both models:
- `checkpoints/distilbert_sst2/42/`: the Kaggle training notebook's output
- `checkpoints/distilbert_sst2_at10/42/`: the Kaggle defenses notebook v1 output

```bash
streamlit run app.py
```

Settings are in `configs/demo.yaml`: the models, input limits (60 words / 400 characters) and the attacks offered. Two environment variables override them:
- `TEXTSHIELD_CHECKPOINT_ROOT`: another checkpoint folder.
- `TEXTSHIELD_DEMO_CONFIG`: another demo config, for example two BiLSTM checkpoints.

The first TextFooler attack ever run downloads its word embeddings and sentence encoder (about 1.2 GB, several minutes). Measured on CPU in the Docker image, attacking both models with a cache already filled:

| Step | Time |
|---|---|
| App start-up | about 20 s |
| DeepWordBug click | about 5 s |
| First TextFooler click after start-up (loads TensorFlow, the sentence encoder and the embeddings) | about 90 s |
| Later TextFooler clicks | about 20 s |

Before recording the demo, run one TextFooler attack to warm up the server.

## Docker
The image (about 5.8 GB, mostly TensorFlow for TextFooler's sentence encoder) holds code and configs only. Checkpoints are mounted at run time, and a named volume keeps the attack downloads between runs.
```bash
docker build -t textshield .
docker run -p 8501:8501 -v "$(pwd)/checkpoints:/app/checkpoints:ro" -v textshield-cache:/home/app textshield
```
Then open http://localhost:8501.

## Project Structure
```
textshield/
├── data/{raw,processed,scripts}/
├── models/{baseline,advanced,utils}.py
├── src/{preprocessing,training,attacks,backtranslation,defenses,evaluation,analysis,report,inference}.py
├── notebooks/{exploration,analysis,kaggle_train,kaggle_attacks,kaggle_defenses}.ipynb
├── configs/                  # base_sst2, 4 clean models, 10 defended, attacks, defenses, analysis
├── results/                  # per-run JSON/CSV, robustness table, defenses, labelling, analysis
├── report/{numbers.md,figures/}
├── docs/                     # back-translation attack and defense design notes
├── tests/
├── app.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Future Work
- **AG News (4-class topic):** planned as a second dataset and supported by the download and
  preprocessing code, but dropped for compute: every model, attack and defense was run on SST-2
  only. Topic classification relies on named entities and keywords, so the attack mix (and the
  share of label-changing edits) would likely differ.
- **Adaptive adversarial training:** regenerate adversarial examples against the current model
  each epoch instead of once against the clean model.
- **Label-noise-free AT:** filter TextFooler examples with a label-preservation check (about
  20% of the AT data is likely mislabelled).
- **Certified defenses** (interval bound propagation) for the BiLSTM.
- **More labels:** valid ASR uses one per-attack preservation rate pooled over models (seed 42,
  ~33 labels per attack); per-model rates and labels on defended models would sharpen it.

## References
- Socher et al. (2013). Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank. EMNLP.
- Morris et al. (2020). TextAttack: A Framework for Adversarial Attacks, Data Augmentation, and Adversarial Training in NLP. EMNLP (demos).
- Gao et al. (2018). Black-box Generation of Adversarial Text Sequences to Evade Deep Learning Classifiers (DeepWordBug). IEEE S&P Workshops.
- Jin et al. (2020). Is BERT Really Robust? A Strong Baseline for Natural Language Attack on Text Classification and Entailment (TextFooler). AAAI.
- Ren et al. (2019). Generating Natural Language Adversarial Examples through Probability Weighted Word Saliency (PWWS). ACL.
- Morris et al. (2020). Reevaluating Adversarial Examples in Natural Language. Findings of EMNLP.
- Wei & Zou (2019). EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks. EMNLP-IJCNLP.
- Sennrich et al. (2016). Improving Neural Machine Translation Models with Monolingual Data (back-translation). ACL.
- Tiedemann & Thottingal (2020). OPUS-MT — Building open translation services for the World. EAMT.
- Goodfellow et al. (2015). Explaining and Harnessing Adversarial Examples. ICLR.
- Sanh et al. (2019). DistilBERT, a distilled version of BERT. NeurIPS EMC² Workshop.
- Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- Reimers & Gurevych (2019). Sentence-BERT. EMNLP-IJCNLP.
- Efron & Tibshirani (1993). An Introduction to the Bootstrap; Holm (1979). A Simple Sequentially Rejective Multiple Test Procedure; McNemar (1947).
