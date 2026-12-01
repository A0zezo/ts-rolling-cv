# ts-rolling-cv

Rolling-origin (walk-forward) cross-validation for time series: fold generator with an optional embargo gap, lag-feature builder, MASE metric, and an evaluation loop that refits per fold and forecasts recursively.

## Why

Shuffled KFold leaks the future into the training set for autocorrelated data. `rolling_origin` guarantees `max(train) < min(test)` (plus an optional gap) on every fold.

## Real output (python demo.py, synthetic series: trend + weekly seasonality + noise, n=400)

```
14 folds, horizon 14, initial window 200
 train_end  MASE model  MASE seasonal naive
       199       1.172                0.896
       213       0.939                0.948
       227       0.673                0.832
       241       1.734                1.482
       255       0.761                0.867
       269       1.090                0.966
       283       1.049                0.931
       297       0.899                0.759
       311       0.855                0.724
       325       0.901                0.729
       339       1.036                1.174
       353       0.834                1.058
       367       1.221                1.048
       381       0.678                0.833
mean MASE: model 0.989  seasonal naive 0.946

one-step MAE with shuffled KFold: 1.652
one-step MAE with walk-forward:   1.645
```

## Honest limits

- On this series the seasonal naive forecast beats the ridge lag model on average (MASE 0.946 vs 0.989): the data is strongly weekly-periodic and the recursive 14-step model accumulates its own prediction errors. That is a real finding, not a bug.
- Shuffled KFold and walk-forward give nearly the same one-step MAE here (1.652 vs 1.645) because lag-1 features generalize across time on stationary-ish data. The leakage danger is larger with overlapping rolling features or trend removal fitted on the full series, which this demo does not do.
- Recursive multi-step forecasting is used; a direct per-horizon model would reduce error accumulation.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 7 tests
```
