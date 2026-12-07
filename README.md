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
```bash
streamlit run app.py
```

## Docker
```bash
docker build -t textshield .
docker run -p 8501:8501 textshield
```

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
