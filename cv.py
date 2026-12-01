"""Rolling-origin (walk-forward) cross-validation for time series, with leakage-safe features."""
from __future__ import annotations
import numpy as np


def rolling_origin(n: int, initial: int, horizon: int, step: int | None = None, gap: int = 0):
    """Yield (train_idx, test_idx). Train always ends before test starts (plus optional gap)."""
    if initial < 1 or horizon < 1 or gap < 0:
        raise ValueError("initial, horizon >= 1 and gap >= 0")
    step = step or horizon
    end = initial
    while end + gap + horizon <= n:
        yield np.arange(0, end), np.arange(end + gap, end + gap + horizon)
        end += step


def lag_features(y: np.ndarray, lags=(1, 2, 7)):
    m = max(lags)
    X = np.column_stack([y[m - l:len(y) - l] for l in lags])
    return X, y[m:], m


def mase(y_true, y_pred, y_train, season=1):
    scale = np.mean(np.abs(y_train[season:] - y_train[:-season]))
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def evaluate(y, make_model, initial, horizon, lags=(1, 2, 7), season=7):
    """Direct one-shot forecast of `horizon` points per fold using lag features at each step (recursive)."""
    rows = []
    for tr, te in rolling_origin(len(y), initial, horizon):
        hist = list(y[tr])
        X, t, _ = lag_features(np.array(hist), lags)
        model = make_model().fit(X, t)
        preds = []
        for _ in te:
            x = np.array([[hist[-l] for l in lags]])
            p = float(model.predict(x)[0]); preds.append(p); hist.append(p)
        naive = [y[tr][-season + (i % season)] for i in range(len(te))]
        rows.append({"train_end": int(tr[-1]),
                     "mase_model": mase(y[te], np.array(preds), y[tr], season),
                     "mase_seasonal_naive": mase(y[te], np.array(naive), y[tr], season)})
    return rows
