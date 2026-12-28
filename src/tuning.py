"""Bayesian hyper-parameter optimisation with Optuna (TPE sampler) and k-fold cross-validation."""
import optuna
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from .models import make_pipeline, suggest_params

optuna.logging.set_verbosity(optuna.logging.WARNING)

TUNABLE = {"logistic_regression", "ridge", "svm", "random_forest", "xgboost", "lightgbm", "catboost"}


def scoring(cfg):
    return "roc_auc" if cfg["task"] == "classification" else "neg_root_mean_squared_error"


def tune_model(name, X, y, cfg):
    tcfg = cfg["tuning"]
    if name not in TUNABLE or tcfg["n_trials"] <= 0:
        return {}, None
    splitter = (StratifiedKFold if cfg["task"] == "classification" else KFold)(
        n_splits=tcfg["cv_folds"], shuffle=True, random_state=cfg["seed"]
    )

    def objective(trial):
        pipe = make_pipeline(name, cfg, suggest_params(trial, name, cfg["task"]))
        return cross_val_score(pipe, X, y, cv=splitter, scoring=scoring(cfg)).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    study.optimize(objective, n_trials=tcfg["n_trials"], timeout=tcfg.get("timeout_per_model"))
    params = dict(study.best_params)
    if name == "lightgbm":
        params["subsample_freq"] = 1
    return params, study.best_value
