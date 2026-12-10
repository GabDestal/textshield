# TextShield — Adversarial Robustness for Text Classification

## Overview
_TODO (3–4 paragraphs): problem, why robustness matters, approach, key findings._

## Installation
**Prerequisites:** Python 3.10, CUDA (optional, for GPU training)

```bash
git clone https://github.com/<your-username>/textshield.git
cd textshield
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
_TODO: SST-2 and AG News — source, sizes, splits, class distribution, preprocessing._

```bash
python data/scripts/download_data.py
```

## Model Architecture
_TODO: baselines (TF-IDF + LogReg, BiLSTM), transformers (DistilBERT, RoBERTa), hyperparameter tuning._

## Training
```bash
python -m src.training --config configs/distilbert_sst2.yaml --seed 42
```

## Evaluation
_TODO: metrics (clean accuracy, attack success rate, adversarial accuracy, perturbation rate, semantic similarity) and results analysis._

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
├── src/{preprocessing,training,attacks,defenses,evaluation,inference}.py
├── notebooks/{exploration,analysis}.ipynb
├── configs/{base_sst2,tfidf_logreg_sst2,bilstm_sst2,distilbert_sst2,roberta_sst2}.yaml
├── tests/test_model.py
├── app.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Future Work
_TODO_

## References
_TODO_
