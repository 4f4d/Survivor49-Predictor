# Survivor Winner Prediction Model

## 7-Seed Ensemble

A machine learning model that predicts Survivor season winners using a 7-seed ensemble of Neural Networks and XGBoost classifiers.

### Results

| Metric | Accuracy |
|--------|----------|
| Winner | 91.7% (44/48 seasons) |
| Top 2 | 91.7% (44/48 seasons) |
| Top 3 | 79.2% (38/48 seasons) |
| Top 4 | 81.2% (39/48 seasons) |
| Top 5 | 89.6% (43/48 seasons) |

### Season 49 Prediction

| Rank | Name | Probability |
|------|------|-------------|
| 1 | Savannah | 35.89% |
| 2 | Rizo | 22.85% |
| 3 | Sage | 18.40% |
| 4 | Sophi | 16.77% |
| 5 | Kristina | 6.10% |

### Model Architecture

- 7-Seed Ensemble averaging for stability
- 4 models per seed: 2 Neural Networks + 2 XGBoost classifiers
- Neural Networks: 512-256-256-128 architecture, 3000 iterations
- XGBoost: 8000 trees, depth 12, learning rate 0.005
- 8 Engineered Features derived from confessional counts, tribal attendance, and vote patterns

### Files

- `predict_winner.py` - Model code
- `submission.csv` - Season 49 predictions
- `requirements.txt` - Python dependencies

### Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 predict_winner.py
```
