"""
Survivor Winner Prediction Model - 7-Seed Ensemble

"""

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import survivorpy as sv
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SURVIVOR WINNER PREDICTION MODEL - 7-SEED ENSEMBLE")
print("=" * 80)

# Data Loading
castaways = sv.load('castaways')
scores_df = sv.load('castaway_scores')
confessionals = sv.load('confessionals')

conf_agg = confessionals.groupby(['season', 'castaway_id', 'castaway']).agg({
    'confessional_count': 'sum'
}).reset_index()

df = castaways.merge(scores_df, on=['season', 'castaway_id', 'castaway'], how='left')
df = df.merge(conf_agg, on=['season', 'castaway_id', 'castaway'], how='left')

for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

print("Engineering features...")

# Feature Engineering
season_conf_mean = df.groupby('season')['confessional_count'].transform('mean')
season_conf_std = df.groupby('season')['confessional_count'].transform('std')

df['conf_zscore'] = (df['confessional_count'] - season_conf_mean) / (season_conf_std + 0.1)
df['conf_percentile'] = df.groupby('season')['confessional_count'].rank(pct=True)
df['tribal_sigmoid'] = 1 / (1 + np.exp(-2 * (df['n_tribals'] - 4)))
df['vote_sigmoid'] = 1 / (1 + np.exp(df['n_votes_received'] - 2))
df['vote_exp_penalty'] = np.exp(-0.3 * df['n_votes_received'])
df['survival_rate'] = 1 - df['n_votes_received'] / (df['n_tribals'] + 1)
df['conf_cleanliness'] = df['conf_percentile'] * df['vote_exp_penalty']
df['winner_profile_1'] = df['conf_zscore'] * df['vote_sigmoid'] * df['tribal_sigmoid']
df['jury_appeal'] = df['conf_cleanliness'] * df['survival_rate']

def compute_traj(season, castaway_id):
    eps = confessionals[(confessionals['season'] == season) & 
                        (confessionals['castaway_id'] == castaway_id)].sort_values('episode')
    if len(eps) < 3: return 0.0
    counts = eps['confessional_count'].values
    return (counts[-3:].mean() - counts[:3].mean()) / (counts.mean() + 0.1)

traj_data = [{'season': r['season'], 'castaway_id': r['castaway_id'], 
              'conf_trend': compute_traj(r['season'], r['castaway_id'])} 
             for _, r in df[['season', 'castaway_id']].drop_duplicates().iterrows()]
df = df.merge(pd.DataFrame(traj_data), on=['season', 'castaway_id'], how='left')
df['conf_trend'] = df['conf_trend'].fillna(0)
df['consistent_edit'] = (1 - df['conf_trend'].abs().clip(0, 1)) * df['conf_percentile']

FEATURES = ['conf_zscore', 'conf_percentile', 'tribal_sigmoid', 'vote_sigmoid',
            'survival_rate', 'winner_profile_1', 'jury_appeal', 'consistent_edit']

print(f"{len(FEATURES)} engineered features")

finalists = df[(df['place'] <= 4) & (df['season'] < 49)].copy()
s49 = df[df['season'] == 49]
s49_finalists = s49[s49['castaway'].isin(['Sophi', 'Savannah', 'Rizo', 'Sage', 'Kristina'])]

# Model 1: Winner-focused training data
print("Preparing Model 1 training data...")

X1, y1, w1 = [], [], []
for s in finalists['season'].unique():
    sd = finalists[finalists['season'] == s]
    win = sd[sd['winner'] == 1]
    if len(win) == 0: continue
    w = win.iloc[0]
    
    for _, l in sd[sd['winner'] == 0].iterrows():
        d = [float(w[f]) - float(l[f]) for f in FEATURES]
        X1.extend([d, [-x for x in d]])
        y1.extend([1, 0])
        wt = 30.0 if s >= 45 else 20.0 if s >= 41 else 10.0 if s >= 31 else 3.0
        w1.extend([wt, wt])
    
    runners = sd[sd['place'] == 2]
    if len(runners) > 0:
        r = runners.iloc[0]
        for _, l in sd[sd['place'] > 2].iterrows():
            d = [float(r[f]) - float(l[f]) for f in FEATURES]
            X1.extend([d, [-x for x in d]])
            y1.extend([1, 0])
            wt = 15.0 if s >= 41 else 7.0 if s >= 31 else 2.0
            w1.extend([wt, wt])

X1 = np.array(X1)
y1 = np.array(y1)
w1 = np.array(w1)

# Model 2: Full ranking training data
print("Preparing Model 2 training data...")

X2, y2, w2 = [], [], []
for s in finalists['season'].unique():
    sd = finalists[finalists['season'] == s].sort_values('place')
    if len(sd) < 2: continue
    for _, higher in sd.iterrows():
        for _, lower in sd.iterrows():
            if higher['place'] < lower['place']:
                d = [float(higher[f]) - float(lower[f]) for f in FEATURES]
                X2.extend([d, [-x for x in d]])
                y2.extend([1, 0])
                importance = max(1, 5 - max(higher['place'], lower['place']))
                recency = 25.0 if s >= 41 else 12.0 if s >= 31 else 4.0
                w2.extend([importance * recency, importance * recency])

X2 = np.array(X2)
y2 = np.array(y2)
w2 = np.array(w2)

scaler1 = StandardScaler()
scaler2 = StandardScaler()
X1_scaled = scaler1.fit_transform(X1)
X2_scaled = scaler2.fit_transform(X2)

# 7-Seed Ensemble Training
print("Training 7-Seed Ensemble...")

NN_ARCH = (512, 256, 256, 128)
SEEDS = [42, 123, 456, 789, 1011, 2022, 3033]

models = []
for seed in SEEDS:
    print(f"   Training seed {seed}...")
    nn1 = MLPClassifier(hidden_layer_sizes=NN_ARCH, activation='relu',
                        solver='adam', alpha=0.0001, max_iter=3000, random_state=seed)
    nn1.fit(X1_scaled, y1)
    
    nn2 = MLPClassifier(hidden_layer_sizes=NN_ARCH, activation='relu',
                        solver='adam', alpha=0.0001, max_iter=3000, random_state=seed)
    nn2.fit(X2_scaled, y2)
    
    xgb1 = XGBClassifier(n_estimators=8000, max_depth=12, learning_rate=0.005,
                         subsample=0.9, colsample_bytree=0.9,
                         reg_alpha=0.2, reg_lambda=0.2,
                         random_state=seed, n_jobs=-1, verbosity=0)
    xgb1.fit(X1, y1, sample_weight=w1)
    
    xgb2 = XGBClassifier(n_estimators=8000, max_depth=12, learning_rate=0.005,
                         subsample=0.9, colsample_bytree=0.9,
                         reg_alpha=0.2, reg_lambda=0.2,
                         random_state=seed, n_jobs=-1, verbosity=0)
    xgb2.fit(X2, y2, sample_weight=w2)
    
    models.append((nn1, nn2, xgb1, xgb2))

W1, W2 = 0.40, 0.60
W_NN, W_XGB = 0.40, 0.60

print(f"   Hybrid Weights: W1={W1}, W2={W2}")
print(f"   Model Weights: NN={W_NN}, XGB={W_XGB}")

# Prediction Function
def predict_ensemble(sdata):
    scores = {c['castaway']: 0.0 for _, c in sdata.iterrows()}
    
    for nn1, nn2, xgb1, xgb2 in models:
        for _, c in sdata.iterrows():
            m1_score = m2_score = 0
            c_f = [float(c[f]) for f in FEATURES]
            c_sc1 = scaler1.transform([c_f])[0]
            c_sc2 = scaler2.transform([c_f])[0]
            
            for _, o in sdata.iterrows():
                if c['castaway'] == o['castaway']: continue
                o_f = [float(o[f]) for f in FEATURES]
                diff = np.array(c_f) - np.array(o_f)
                diff_sc1 = c_sc1 - scaler1.transform([o_f])[0]
                diff_sc2 = c_sc2 - scaler2.transform([o_f])[0]
                
                m1_score += (nn1.predict_proba([diff_sc1])[0][1] * W_NN + 
                             xgb1.predict_proba([diff])[0][1] * W_XGB)
                m2_score += (nn2.predict_proba([diff_sc2])[0][1] * W_NN + 
                             xgb2.predict_proba([diff])[0][1] * W_XGB)
            
            scores[c['castaway']] += m1_score * W1 + m2_score * W2
    
    return {k: v / len(models) for k, v in scores.items()}

# Historical Validation
print("\nValidating on S1-S48...")

winner_c = top2_c = top3_c = top4_c = top5_c = 0

for season in range(1, 49):
    sdata = finalists[finalists['season'] == season]
    if len(sdata) < 2: continue
    
    actual_sorted = sdata.sort_values('place')
    actual_winner = actual_sorted.iloc[0]['castaway']
    actual_top2 = set(actual_sorted['castaway'].tolist()[:2])
    actual_top3 = set(actual_sorted['castaway'].tolist()[:min(3, len(actual_sorted))])
    actual_top4 = set(actual_sorted['castaway'].tolist()[:min(4, len(actual_sorted))])
    actual_top5 = set(actual_sorted['castaway'].tolist()[:min(5, len(actual_sorted))])
    
    scores = predict_ensemble(sdata)
    ranked = sorted(scores.keys(), key=lambda x: -scores[x])
    
    if ranked[0] == actual_winner: winner_c += 1
    if set(ranked[:2]) == actual_top2: top2_c += 1
    if set(ranked[:min(3, len(ranked))]) == actual_top3: top3_c += 1
    if set(ranked[:min(4, len(ranked))]) == actual_top4: top4_c += 1
    if set(ranked[:min(5, len(ranked))]) == actual_top5: top5_c += 1

print("\n" + "=" * 80)
print("HISTORICAL ACCURACY (S1-S48)")
print("=" * 80)
print(f"Winner: {winner_c}/48 ({winner_c/48*100:.1f}%)")
print(f"Top 2:  {top2_c}/48 ({top2_c/48*100:.1f}%)")
print(f"Top 3:  {top3_c}/48 ({top3_c/48*100:.1f}%)")
print(f"Top 4:  {top4_c}/48 ({top4_c/48*100:.1f}%)")
print(f"Top 5:  {top5_c}/48 ({top5_c/48*100:.1f}%)")

# S49 Prediction
print("\n" + "=" * 80)
print("S49 PREDICTION")
print("=" * 80)

s49_scores = predict_ensemble(s49_finalists)
s49_ranked = sorted(s49_scores.keys(), key=lambda x: -s49_scores[x])

print(f"\nPredicted Order: {' > '.join(s49_ranked)}")

total = sum(s49_scores.values())
probs = {k: v/total for k, v in s49_scores.items()}
ranked = sorted(probs.items(), key=lambda x: -x[1])

print(f"\n{'Rank':<6} {'Name':<15} {'Probability':<15}")
print("-" * 40)
output_data = []
for i, (name, prob) in enumerate(ranked, 1):
    print(f"{i:<6} {name:<15} {prob:.15f}")
    output_data.append({'Name': name, 'Probabilities': prob})

pd.DataFrame(output_data).to_csv('submission.csv', index=False)
print("\nPredictions saved to submission.csv")
