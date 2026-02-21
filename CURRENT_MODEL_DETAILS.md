# Model Details

## Architecture

```
7-SEED ENSEMBLE
Seeds: 42, 123, 456, 789, 1011, 2022, 3033

For each seed, 4 models are trained:
- Model 1 (40% weight): Winner-focused
  - NN1: 512-256-256-128, 3000 iterations
  - XGB1: 8000 trees, depth 12
  
- Model 2 (60% weight): Full ranking
  - NN2: 512-256-256-128, 3000 iterations
  - XGB2: 8000 trees, depth 12
  
Inner model weights: NN=40%, XGB=60%
```

## 8 Engineered Features

| Feature | Description |
|---------|-------------|
| conf_zscore | Confessional z-score within season |
| conf_percentile | Confessional percentile rank |
| tribal_sigmoid | Tribal council participation |
| vote_sigmoid | Vote safety score |
| survival_rate | Votes received vs tribals attended |
| winner_profile_1 | Composite winner signal |
| jury_appeal | Likability score |
| consistent_edit | Stable confessional trajectory |

## Historical Accuracy (S1-S48)

| Metric | Result |
|--------|--------|
| Winner | 91.7% (44/48) |
| Top 2 | 91.7% (44/48) |
| Top 3 | 79.2% (38/48) |
| Top 4 | 81.2% (39/48) |
| Top 5 | 89.6% (43/48) |

## S49 Prediction

| Rank | Name | Probability |
|------|------|-------------|
| 1 | Savannah | 35.89% |
| 2 | Rizo | 22.85% |
| 3 | Sage | 18.40% |
| 4 | Sophi | 16.77% |
| 5 | Kristina | 6.10% |
