"""End-to-end experiment: tuning, repeated cross-validation, model selection, calibration,
held-out evaluation with bootstrap CIs, statistical comparison, SHAP explanations and reporting.

Usage:
    python -m src.train            # full experiment (settings from config.yaml)
    python -m src.train --fast     # quick smoke run used by the test-suite / CI
"""
import argparse
import json
import os
import platform
import random
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import plots
from .config import ROOT, is_classification, load_config
from .data import load_dataset, train_test
from .evaluation import (
    HIGHER_IS_BETTER,
    METRIC_LABELS,
    bootstrap_ci,
    choose_threshold,
    corrected_resampled_ttest,
    cross_validate_model,
    decision_curve,
    predict_scores,
)
from .explain import explain
from .models import DISPLAY_NAMES, PlattCalibratedModel, make_pipeline, make_stacking
from .tuning import tune_model


def apply_fast_mode(cfg):
    fast = cfg.get("fast", {})
    cfg["models"] = fast["models"] if "models" in fast else ["dummy", *cfg["models"][1:2], "lightgbm"]
    cfg["tuning"]["n_trials"] = fast.get("n_trials", 2)
    cfg["tuning"]["cv_folds"] = 2
    cfg["evaluation"].update(cv_folds=3, cv_repeats=1, n_bootstrap=30)
    cfg["explain"].update(n_background=10, n_explain=10)
    cfg["_max_rows"] = fast.get("max_rows", 600)
    return cfg


def fmt(mean, std=None, metric=None):
    digits = 0 if metric in ("rmse", "mae") and abs(mean) > 100 else 3
    s = f"{mean:,.{digits}f}"
    return s if std is None else f"{s} ± {std:,.{digits}f}"


def run(cfg, out_dir: Path):
    t0 = time.time()
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    task = cfg["task"]
    clf = is_classification(cfg)
    primary = cfg["evaluation"]["primary_metric"]

    reports, figs, models_dir = out_dir / "reports", out_dir / "reports" / "figures", out_dir / "saved_models"
    for d in (reports, figs, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = load_dataset(cfg)
    if cfg.get("_max_rows") and len(df) > cfg["_max_rows"]:
        df = df.sample(cfg["_max_rows"], random_state=seed).reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test(cfg, df)
    if clf:
        cfg["_pos_weight"] = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    print(f"[data] {len(df)} rows | train={len(X_train)} test={len(X_test)}")

    plots.target_distribution(df, cfg, figs / "target_distribution.png")
    plots.missing_values(df, cfg, figs / "missing_values.png")
    plots.correlation_heatmap(df[[f["name"] for f in cfg["features"]] + [cfg["target"]["name"]]], figs / "correlation.png")

    # 1. Hyper-parameter optimisation
    pipelines, best_params, tuning_scores = {}, {}, {}
    for name in [m for m in cfg["models"] if m != "stacking"]:
        start = time.time()
        params, score = tune_model(name, X_train, y_train, cfg)
        pipelines[name], best_params[name], tuning_scores[name] = make_pipeline(name, cfg, params), params, score
        print(f"[tune] {DISPLAY_NAMES[name]:<22} {time.time() - start:6.1f}s  best={score}")
    if "stacking" in cfg["models"]:
        base = cfg.get("stacking_base") or [m for m in pipelines if m not in ("dummy",)]
        pipelines["stacking"] = make_stacking({m: pipelines[m] for m in base}, cfg)
        best_params["stacking"] = {"base_models": base}

    # 2. Repeated k-fold cross-validation on the training set
    cv_frames, oof = [], {}
    for name, pipe in pipelines.items():
        start = time.time()
        fold_df, oof[name] = cross_validate_model(pipe, X_train, y_train, cfg)
        cv_frames.append(fold_df.assign(model=name))
        print(f"[cv]   {DISPLAY_NAMES[name]:<22} {time.time() - start:6.1f}s  {primary}={fold_df[primary].mean():.4f}")
    cv_df = pd.concat(cv_frames, ignore_index=True)
    cv_df.to_csv(reports / "cv_scores.csv", index=False)
    metric_cols = [c for c in cv_df.columns if c in HIGHER_IS_BETTER]
    cv_summary = cv_df.groupby("model")[metric_cols + ["fit_seconds"]].agg(["mean", "std"])
    cv_summary.to_csv(reports / "cv_summary.csv")

    means = cv_df.groupby("model")[primary].mean().drop("dummy", errors="ignore")
    best = means.idxmax() if HIGHER_IS_BETTER[primary] else means.idxmin()
    print(f"[select] best model by CV {primary}: {DISPLAY_NAMES[best]}")

    # 3. Statistical comparison against the selected model
    n_val = len(X_train) / cfg["evaluation"]["cv_folds"]
    sig_rows = []
    for name in pipelines:
        if name == best:
            continue
        t, p = corrected_resampled_ttest(
            cv_df.loc[cv_df.model == best, primary].values, cv_df.loc[cv_df.model == name, primary].values,
            len(X_train) - n_val, n_val,
        )
        sig_rows.append({"model": name, "comparison": f"{best} vs {name}", "t_statistic": t, "p_value": p})
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(reports / "significance_tests.csv", index=False)

    # 4. Refit on the full training set; evaluate on the untouched test set
    fitted, test_scores = {}, {}
    for name, pipe in pipelines.items():
        fitted[name] = sklearn.base.clone(pipe).fit(X_train, y_train)
        test_scores[name] = predict_scores(fitted[name], X_test, task)

    threshold = 0.5
    if clf:
        final_model = PlattCalibratedModel(pipelines[best], oof[best], y_train.values).fit(X_train, y_train)
        threshold = choose_threshold(y_train.values, final_model.calibrate(oof[best]), cfg["evaluation"]["threshold_strategy"])
        final_scores = final_model.predict_proba(X_test)[:, 1]
    else:
        final_model, final_scores = fitted[best], test_scores[best]

    n_boot = cfg["evaluation"]["n_bootstrap"]
    test_rows = []
    for name, scores in list(test_scores.items()) + [("final", final_scores)]:
        thr = threshold if name == "final" else 0.5
        for metric, (value, lo, hi) in bootstrap_ci(task, y_test.values, scores, thr, n_boot, seed=seed).items():
            test_rows.append({"model": name, "metric": metric, "value": value, "ci_low": lo, "ci_high": hi})
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(reports / "test_metrics.csv", index=False)
    final_metrics = {r.metric: {"value": r.value, "ci_low": r.ci_low, "ci_high": r.ci_high}
                     for r in test_df[test_df.model == "final"].itertuples()}

    # 5. Figures
    plots.cv_boxplot(cv_df, primary, METRIC_LABELS[primary], figs / "cv_model_comparison.png")
    if clf:
        curves = {k: v for k, v in test_scores.items() if k != "dummy"}
        plots.roc_curves(y_test.values, curves, figs / "roc_curves.png")
        plots.pr_curves(y_test.values, curves, figs / "pr_curves.png")
        plots.calibration_plot(y_test.values, test_scores[best], final_scores, figs / "calibration.png")
        plots.confusion(y_test.values, (final_scores >= threshold).astype(int),
                        [cfg["target"]["negative_label"], cfg["target"]["positive_label"]], figs / "confusion_matrix.png")
        if cfg["evaluation"].get("decision_curve"):
            plots.decision_curve_plot(decision_curve(y_test.values, final_scores), figs / "decision_curve.png")
        else:
            (figs / "decision_curve.png").unlink(missing_ok=True)
    else:
        plots.predicted_vs_actual(y_test.values, final_scores, cfg["target"]["label"], figs / "predicted_vs_actual.png")
        plots.residuals(y_test.values, final_scores, figs / "residuals.png")

    # 6. Explainability
    ecfg = cfg["explain"]
    background = X_train.sample(min(ecfg["n_background"], len(X_train)), random_state=seed)
    sample = X_test.sample(min(ecfg["n_explain"], len(X_test)), random_state=seed)
    start = time.time()
    explanation = explain(final_model, cfg, background, sample)
    plots.shap_beeswarm(explanation, figs / "shap_summary.png")
    plots.shap_bar(explanation, figs / "shap_importance.png")
    shap_importance = (
        pd.Series(np.abs(explanation.values).mean(0), index=explanation.feature_names).sort_values(ascending=False)
    )
    shap_importance.rename("mean_abs_shap").to_csv(reports / "shap_importance.csv")
    print(f"[shap] {time.time() - start:.1f}s")

    # 7. Persist model bundle and metadata
    fd, staged = tempfile.mkstemp(dir=models_dir, suffix=".joblib.tmp")  # unique per run
    os.close(fd)
    joblib.dump(
        {"model": final_model, "task": task, "threshold": threshold, "best_model": best,
         "features": [f["name"] for f in cfg["features"]], "background": background, "config": cfg},
        staged, compress=3,
    )
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(staged, 0o666 & ~umask & ~0o022)  # never group/other-writable: the app deserializes this bundle
    os.replace(staged, models_dir / "model_bundle.joblib")  # atomic: never a partial bundle
    with open(reports / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2, default=str)

    import catboost, lightgbm, optuna, shap, xgboost  # noqa: E401

    summary = {
        "best_model": best,
        "best_model_name": DISPLAY_NAMES[best],
        "primary_metric": primary,
        "threshold": threshold,
        "calibration": "Platt scaling on out-of-fold predictions" if clf else None,
        "n_rows": len(df), "n_train": len(X_train), "n_test": len(X_test), "n_features": len(cfg["features"]),
        "prevalence": float(df[cfg["target"]["name"]].mean()) if clf else None,
        "cv": f"{cfg['evaluation']['cv_folds']}-fold x {cfg['evaluation']['cv_repeats']} repeats",
        "n_trials": cfg["tuning"]["n_trials"],
        "final_test_metrics": final_metrics,
        "cv_summary": {m: {k: {"mean": float(cv_summary.loc[m, (k, "mean")]), "std": float(cv_summary.loc[m, (k, "std")])}
                           for k in metric_cols} for m in cv_summary.index},
        "top_features": shap_importance.head(10).round(5).to_dict(),
        "runtime_minutes": round((time.time() - t0) / 60, 1),
        "environment": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__, "catboost": catboost.__version__, "optuna": optuna.__version__,
            "shap": shap.__version__,
        },
    }
    with open(reports / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_results_markdown(cfg, summary, cv_summary, test_df, sig_df, reports / "results.md")
    print(f"[done] {summary['runtime_minutes']} min — final test {primary}={final_metrics[primary]['value']:.4f}")
    return summary


def write_results_markdown(cfg, summary, cv_summary, test_df, sig_df, path):
    primary = summary["primary_metric"]
    metrics = cfg["evaluation"]["report_metrics"]
    order = sorted(cv_summary.index, key=lambda m: cv_summary.loc[m, (primary, "mean")], reverse=HIGHER_IS_BETTER[primary])
    lines = [f"# Results — {cfg['title']}", "",
             f"Selected model: **{summary['best_model_name']}** (highest mean CV {METRIC_LABELS[primary]}).", "",
             f"## Cross-validation ({summary['cv']}, training set, n={summary['n_train']})", "",
             "| Model | " + " | ".join(METRIC_LABELS[m] for m in metrics) + " | Fit time (s) |",
             "|---" * (len(metrics) + 2) + "|"]
    for m in order:
        cells = [fmt(cv_summary.loc[m, (k, "mean")], cv_summary.loc[m, (k, "std")], k) for k in metrics]
        name = f"**{DISPLAY_NAMES[m]}**" if m == summary["best_model"] else DISPLAY_NAMES[m]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {cv_summary.loc[m, ('fit_seconds', 'mean')]:.2f} |")
    lines += ["", f"## Held-out test set (n={summary['n_test']}), 95% bootstrap CI", "",
              "| Model | " + " | ".join(METRIC_LABELS[m] for m in metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for m in order + ["final"]:
        sub = test_df[test_df.model == m].set_index("metric")
        cells = [f"{fmt(sub.loc[k, 'value'], metric=k)} ({fmt(sub.loc[k, 'ci_low'], metric=k)}–{fmt(sub.loc[k, 'ci_high'], metric=k)})"
                 for k in metrics]
        name = (f"**Final: calibrated {summary['best_model_name']} @ threshold {summary['threshold']:.3f}**"
                if m == "final" and cfg["task"] == "classification" else
                f"**Final: {summary['best_model_name']}**" if m == "final" else DISPLAY_NAMES[m])
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if len(sig_df):
        lines += ["", f"## Statistical comparison (corrected resampled t-test on CV {METRIC_LABELS[primary]})", "",
                  "| Comparison | t | p-value |", "|---|---|---|"]
        for r in sig_df.itertuples():
            lines.append(f"| {DISPLAY_NAMES[summary['best_model']]} vs {DISPLAY_NAMES[r.model]} | {r.t_statistic:.2f} | {'<0.0001' if r.p_value < 1e-4 else f'{r.p_value:.4f}'} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--fast", action="store_true", help="Quick smoke run (few models, trials and rows)")
    parser.add_argument("--output-dir", default=None,
                        help="Where reports/ and saved_models/ are written (default: repo root, or a temp dir with --fast)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.fast:
        cfg = apply_fast_mode(cfg)
    output_dir = args.output_dir or (tempfile.mkdtemp(prefix="fast_run_") if args.fast else ROOT)
    return run(cfg, Path(output_dir))


if __name__ == "__main__":
    main()
