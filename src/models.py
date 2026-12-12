"""Model zoo, Optuna search spaces and a Platt-scaling calibration wrapper."""
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier, XGBRegressor

from .features import build_preprocessor

DISPLAY_NAMES = {
    "dummy": "Dummy baseline",
    "logistic_regression": "Logistic Regression",
    "ridge": "Ridge Regression",
    "svm": "SVM (RBF kernel)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "stacking": "Stacking Ensemble",
}


def suggest_params(trial, name, task):
    """Optuna search space for each tunable model."""
    if name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 100, log=True)}
    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 100, log=True)}
    if name == "svm":
        return {
            "C": trial.suggest_float("C", 1e-2, 100, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1, log=True),
        }
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
    if name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 200, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
        }
    return {}


def make_estimator(name, cfg, params=None):
    params = dict(params or {})
    seed = cfg["seed"]
    balanced = cfg.get("imbalanced", False)
    if cfg["task"] == "classification":
        weight = "balanced" if balanced else None
        if name == "dummy":
            return DummyClassifier(strategy="prior")
        if name == "logistic_regression":
            return LogisticRegression(max_iter=5000, class_weight=weight, **params)
        if name == "svm":
            return SVC(probability=True, class_weight=weight, random_state=seed, **params)
        if name == "random_forest":
            return RandomForestClassifier(class_weight=weight, random_state=seed, n_jobs=-1, **params)
        if name == "xgboost":
            spw = cfg.get("_pos_weight", 1.0) if balanced else 1.0
            return XGBClassifier(
                scale_pos_weight=spw, eval_metric="logloss", random_state=seed, n_jobs=-1, **params
            )
        if name == "lightgbm":
            return LGBMClassifier(class_weight=weight, random_state=seed, n_jobs=-1, verbose=-1, **params)
        if name == "catboost":
            return CatBoostClassifier(
                auto_class_weights="Balanced" if balanced else None,
                random_seed=seed,
                verbose=0,
                thread_count=-1,
                allow_writing_files=False,
                **params,
            )
    else:
        if name == "dummy":
            return DummyRegressor(strategy="mean")
        if name == "ridge":
            return Ridge(**params)
        if name == "random_forest":
            return RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
        if name == "xgboost":
            return XGBRegressor(random_state=seed, n_jobs=-1, **params)
        if name == "lightgbm":
            return LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **params)
        if name == "catboost":
            return CatBoostRegressor(
                random_seed=seed, verbose=0, thread_count=-1, allow_writing_files=False, **params
            )
    raise ValueError(f"Unknown model '{name}' for task {cfg['task']}")


def make_pipeline(name, cfg, params=None):
    return Pipeline([("preprocess", build_preprocessor(cfg)), ("model", make_estimator(name, cfg, params))])


def make_stacking(base_pipelines, cfg):
    """Stack tuned base pipelines with a regularised linear meta-learner (5-fold out-of-fold stacking)."""
    estimators = [(name, clone(pipe)) for name, pipe in base_pipelines.items()]
    if cfg["task"] == "classification":
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=5000),
            cv=5,
            stack_method="predict_proba",
        )
    return StackingRegressor(estimators=estimators, final_estimator=RidgeCV(), cv=5)


class PlattCalibratedModel(BaseEstimator, ClassifierMixin):
    """Classifier whose probabilities are recalibrated with Platt scaling fitted on out-of-fold predictions."""

    def __init__(self, base_estimator, oof_proba, y):
        self.base_estimator = base_estimator
        self.oof_proba = oof_proba
        self.y = y

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, X, y):
        self.calibrator_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(self.oof_proba), self.y)
        self.estimator_ = clone(self.base_estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        self.oof_proba = None
        self.y = None
        return self

    def calibrate(self, proba):
        return self.calibrator_.predict_proba(self._logit(proba))[:, 1]

    def predict_proba(self, X):
        p = self.calibrate(self.estimator_.predict_proba(X)[:, 1])
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
