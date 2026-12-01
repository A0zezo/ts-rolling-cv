import numpy as np, pytest
from sklearn.linear_model import Ridge
from cv import evaluate, lag_features, mase, rolling_origin


def test_folds_never_leak():
    for tr, te in rolling_origin(100, 50, 10, gap=2):
        assert tr.max() < te.min() and te.min() - tr.max() == 3


def test_fold_count():
    assert len(list(rolling_origin(100, 50, 10))) == 5
    assert list(rolling_origin(10, 20, 5)) == []


def test_step_overlap():
    folds = list(rolling_origin(60, 30, 10, step=5))
    assert folds[1][0].max() - folds[0][0].max() == 5


def test_lag_features_alignment():
    y = np.arange(20.0)
    X, t, m = lag_features(y, (1, 3))
    assert m == 3 and X[0].tolist() == [2.0, 0.0] and t[0] == 3.0


def test_mase_naive_is_one_in_sample_scale():
    y = np.array([1.0, 2, 3, 4, 5])
    assert mase(np.array([6.0]), np.array([5.0]), y) == pytest.approx(1.0)


def test_evaluate_beats_naive_on_trend():
    t = np.arange(300.0); y = 2 * t + np.sin(t)
    rows = evaluate(y, lambda: Ridge(1e-6), 150, 10)
    assert rows and all(r["mase_model"] < r["mase_seasonal_naive"] for r in rows)


def test_invalid():
    with pytest.raises(ValueError):
        list(rolling_origin(10, 0, 1))
