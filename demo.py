import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from cv import evaluate, lag_features, rolling_origin

rng = np.random.default_rng(0)
n = 400
t = np.arange(n)
y = 50 + 0.05 * t + 8 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1.5, n)

rows = evaluate(y, lambda: Ridge(alpha=1.0), initial=200, horizon=14)
print(f"{len(rows)} folds, horizon 14, initial window 200")
print(f"{'train_end':>10}{'MASE model':>12}{'MASE seasonal naive':>21}")
for r in rows:
    print(f"{r['train_end']:>10}{r['mase_model']:>12.3f}{r['mase_seasonal_naive']:>21.3f}")
print(f"mean MASE: model {np.mean([r['mase_model'] for r in rows]):.3f}  seasonal naive {np.mean([r['mase_seasonal_naive'] for r in rows]):.3f}")

# why shuffled KFold is wrong for time series: one-step lag model, same data
X, tgt, _ = lag_features(y, (1, 2, 7))
kf = np.mean([np.mean(np.abs(Ridge(1.0).fit(X[a], tgt[a]).predict(X[b]) - tgt[b]))
              for a, b in KFold(5, shuffle=True, random_state=0).split(X)])
wf = []
for a, b in rolling_origin(len(tgt), 200, 14):
    wf.append(np.mean(np.abs(Ridge(1.0).fit(X[a], tgt[a]).predict(X[b]) - tgt[b])))
print(f"\none-step MAE with shuffled KFold: {kf:.3f}")
print(f"one-step MAE with walk-forward:   {np.mean(wf):.3f}")
