import numpy as np

from src.evaluation import (
    bootstrap_ci,
    choose_threshold,
    corrected_resampled_ttest,
    decision_curve,
    expected_calibration_error,
    regression_metrics,
)

rng = np.random.default_rng(0)


def test_perfect_calibration_has_zero_ece():
    proba = np.repeat([0.0, 1.0], 50)
    assert expected_calibration_error(proba.astype(int), proba) == 0


def test_bootstrap_interval_contains_point_estimate():
    y = rng.integers(0, 2, 300)
    proba = np.clip(y * 0.6 + rng.random(300) * 0.4, 0, 1)
    for value, lo, hi in bootstrap_ci("classification", y, proba, n_boot=100).values():
        assert lo - 1e-9 <= value <= hi + 1e-9


def test_threshold_in_unit_interval():
    y = rng.integers(0, 2, 200)
    proba = np.clip(y * 0.5 + rng.random(200) * 0.5, 0, 1)
    for strategy in ("youden", "f1"):
        assert 0 < choose_threshold(y, proba, strategy) < 1


def test_corrected_ttest_identical_scores():
    a = rng.random(10)
    assert corrected_resampled_ttest(a, a, 400, 100) == (0.0, 1.0)


def test_corrected_ttest_constant_advantage():
    t, p = corrected_resampled_ttest(np.full(10, 0.9), np.full(10, 0.8), 400, 100)
    assert t == np.inf and p == 0.0


def test_decision_curve_treat_none_is_zero():
    y = rng.integers(0, 2, 100)
    assert (decision_curve(y, rng.random(100))["treat_none"] == 0).all()


def test_regression_metrics_perfect_prediction():
    y = rng.random(50) + 1
    m = regression_metrics(y, y)
    assert m["rmse"] == 0 and m["r2"] == 1
