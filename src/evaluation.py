"""Metrics, repeated cross-validation, bootstrap confidence intervals and statistical tests."""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold

HIGHER_IS_BETTER = {
    "roc_auc": True, "pr_auc": True, "brier": False, "ece": False, "accuracy": True,
    "balanced_accuracy": True, "sensitivity": True, "specificity": True, "ppv": True, "npv": True,
    "f1": True, "mcc": True, "rmse": False, "mae": False, "mape": False, "r2": True,
}

METRIC_LABELS = {
    "roc_auc": "ROC AUC", "pr_auc": "PR AUC", "brier": "Brier score", "ece": "ECE",
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "sensitivity": "Sensitivity (recall)",
    "specificity": "Specificity", "ppv": "Precision (PPV)", "npv": "NPV", "f1": "F1 score", "mcc": "MCC",
    "rmse": "RMSE", "mae": "MAE", "mape": "MAPE", "r2": "R²",
}


def expected_calibration_error(y, proba, n_bins=10):
    y, proba = np.asarray(y), np.asarray(proba)
    bins = np.minimum((proba * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - proba[mask].mean())
    return float(ece)


def classification_metrics(y, proba, threshold=0.5):
    y, proba = np.asarray(y), np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "brier": brier_score_loss(y, proba),
        "ece": expected_calibration_error(y, proba),
        "accuracy": div(tp + tn, len(y)),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "ppv": div(tp, tp + fp),
        "npv": div(tn, tn + fn),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
    }


def regression_metrics(y, pred):
    return {
        "rmse": mean_squared_error(y, pred) ** 0.5,
        "mae": mean_absolute_error(y, pred),
        "mape": mean_absolute_percentage_error(y, pred),
        "r2": r2_score(y, pred),
    }


def compute_metrics(task, y, pred, threshold=0.5):
    if task == "classification":
        return classification_metrics(y, pred, threshold)
    return regression_metrics(y, pred)


def predict_scores(model, X, task):
    return model.predict_proba(X)[:, 1] if task == "classification" else model.predict(X)


def cross_validate_model(pipe, X, y, cfg):
    """Repeated (stratified) k-fold CV. Returns per-fold metrics and out-of-fold scores from the first repeat."""
    ecfg = cfg["evaluation"]
    task = cfg["task"]
    splitter_cls = RepeatedStratifiedKFold if task == "classification" else RepeatedKFold
    splitter = splitter_cls(n_splits=ecfg["cv_folds"], n_repeats=ecfg["cv_repeats"], random_state=cfg["seed"])
    rows, oof = [], np.zeros(len(y))
    for i, (tr, va) in enumerate(splitter.split(X, y)):
        start = time.perf_counter()
        model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        scores = predict_scores(model, X.iloc[va], task)
        if i < ecfg["cv_folds"]:
            oof[va] = scores
        row = compute_metrics(task, y.iloc[va], scores)
        row.update(repeat=i // ecfg["cv_folds"], fold=i % ecfg["cv_folds"], fit_seconds=time.perf_counter() - start)
        rows.append(row)
    return pd.DataFrame(rows), oof


def bootstrap_ci(task, y, scores, threshold=0.5, n_boot=1000, alpha=0.05, seed=42):
    """Percentile bootstrap confidence intervals for every metric."""
    y, scores = np.asarray(y), np.asarray(scores)
    rng = np.random.default_rng(seed)
    point = compute_metrics(task, y, scores, threshold)
    samples = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if task == "classification" and len(np.unique(y[idx])) < 2:
            continue
        for k, v in compute_metrics(task, y[idx], scores[idx], threshold).items():
            samples[k].append(v)
    return {
        k: (point[k], float(np.quantile(samples[k], alpha / 2)), float(np.quantile(samples[k], 1 - alpha / 2)))
        for k in point
    }


def corrected_resampled_ttest(scores_a, scores_b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV scores."""
    d = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return (0.0, 1.0) if d.mean() == 0 else (float(np.sign(d.mean()) * np.inf), 0.0)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def choose_threshold(y, proba, strategy="youden"):
    """Decision threshold chosen on out-of-fold training predictions (never on the test set)."""
    if strategy == "f1":
        prec, rec, thr = precision_recall_curve(y, proba)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
        f1 = np.where((thr >= 0.01) & (thr <= 0.99), f1[:-1], -1.0)
        return float(np.clip(thr[np.argmax(f1)], 0.01, 0.99))
    fpr, tpr, thr = roc_curve(y, proba)
    best = np.argmax(tpr - fpr)
    return float(np.clip(thr[best], 0.01, 0.99))


def decision_curve(y, proba, thresholds=None):
    """Net benefit of the model vs treat-all / treat-none strategies (Vickers & Elkin, 2006)."""
    y, proba = np.asarray(y), np.asarray(proba)
    thresholds = np.linspace(0.01, 0.8, 80) if thresholds is None else thresholds
    n, prevalence = len(y), y.mean()
    rows = []
    for t in thresholds:
        pred = proba >= t
        tp = (pred & (y == 1)).sum() / n
        fp = (pred & (y == 0)).sum() / n
        w = t / (1 - t)
        rows.append({"threshold": t, "model": tp - fp * w, "treat_all": prevalence - (1 - prevalence) * w, "treat_none": 0.0})
    return pd.DataFrame(rows)
