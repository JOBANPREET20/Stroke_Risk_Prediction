"""Publication-style figures (saved as PNG at 150 dpi)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from .models import DISPLAY_NAMES  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = sns.color_palette("tab10")


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def target_distribution(df, cfg, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    target = cfg["target"]["name"]
    if cfg["task"] == "classification":
        counts = df[target].map({1: cfg["target"]["positive_label"], 0: cfg["target"]["negative_label"]}).value_counts()
        sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=[PALETTE[0], PALETTE[3]], hue=counts.index, legend=False)
        for i, v in enumerate(counts.values):
            ax.text(i, v, f"{v} ({v / counts.sum():.1%})", ha="center", va="bottom")
        ax.set_ylabel("Count")
    else:
        sns.histplot(df[target], bins=50, kde=True, ax=ax, color=PALETTE[0])
    ax.set_title(f"Distribution of {cfg['target']['label']}")
    ax.set_xlabel(cfg["target"]["label"])
    _save(fig, path)


def missing_values(df, cfg, path):
    labels = {f["name"]: f["label"] for f in cfg["features"]}
    miss = df[list(labels)].isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(6, max(2.5, 0.3 * len(miss) + 1)))
    if len(miss):
        sns.barplot(x=miss.values * 100, y=[labels[c] for c in miss.index], ax=ax, color=PALETTE[1])
        ax.set_xlabel("Missing (%)")
    else:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=14)
        ax.axis("off")
    ax.set_title("Missing values per feature")
    _save(fig, path)


def correlation_heatmap(df, path):
    num = df.select_dtypes("number")
    n = num.shape[1]
    fig, ax = plt.subplots(figsize=(min(18, 2 + 0.55 * n), min(15, 1.5 + 0.45 * n)))
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    sns.heatmap(num.corr(method="spearman"), mask=mask, cmap="vlag", center=0, annot=n <= 12, fmt=".2f",
                square=True, cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Spearman correlation matrix")
    _save(fig, path)


def cv_boxplot(cv_df, metric, label, path):
    order = cv_df.groupby("model")[metric].mean().sort_values(ascending=metric in ("rmse", "mae", "mape", "brier")).index
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(order) + 1.5))
    names = [DISPLAY_NAMES[m] for m in order]
    data = cv_df.assign(model_name=cv_df["model"].map(DISPLAY_NAMES))
    sns.boxplot(data=data, x=metric, y="model_name", order=names, ax=ax, color=PALETTE[0], width=0.5, fliersize=0)
    sns.stripplot(data=data, x=metric, y="model_name", order=names, ax=ax, color="black", size=3, alpha=0.6)
    ax.set_xlabel(f"{label} (cross-validation folds)")
    ax.set_ylabel("")
    ax.set_title("Model comparison — repeated k-fold cross-validation")
    _save(fig, path)


def roc_curves(y, scores, path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for i, (name, s) in enumerate(scores.items()):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=PALETTE[i % 10], lw=1.6, label=f"{DISPLAY_NAMES[name]} (AUC={roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate (1 − specificity)", ylabel="True positive rate (sensitivity)",
           title="ROC curves — held-out test set")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)


def pr_curves(y, scores, path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for i, (name, s) in enumerate(scores.items()):
        prec, rec, _ = precision_recall_curve(y, s)
        ax.plot(rec, prec, color=PALETTE[i % 10], lw=1.6, label=DISPLAY_NAMES[name])
    ax.axhline(np.mean(y), color="k", ls="--", lw=1, label=f"Prevalence ({np.mean(y):.2f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curves — held-out test set")
    ax.legend(loc="best", fontsize=8)
    _save(fig, path)


def calibration_plot(y, uncalibrated, calibrated, path):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    for s, label, c in [(uncalibrated, "Before calibration", PALETTE[1]), (calibrated, "After Platt scaling", PALETTE[0])]:
        frac, mean = calibration_curve(y, s, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, "o-", color=c, label=label)
        ax2.hist(s, bins=20, range=(0, 1), alpha=0.5, color=c)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.set(ylabel="Observed frequency", title="Reliability diagram — held-out test set")
    ax.legend()
    ax2.set(xlabel="Predicted probability", ylabel="Count")
    _save(fig, path)


def confusion(y, pred, labels, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=labels, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (tuned threshold)")
    ax.grid(False)
    _save(fig, path)


def decision_curve_plot(dca, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(dca["threshold"], dca["model"], color=PALETTE[0], lw=2, label="Model")
    ax.plot(dca["threshold"], dca["treat_all"], color=PALETTE[3], ls="--", label="Treat all")
    ax.plot(dca["threshold"], dca["treat_none"], color="k", ls=":", label="Treat none")
    top = max(dca["model"].max(), dca["treat_all"].max())
    ax.set_ylim(-0.05 * max(top, 0.01), top * 1.15 + 1e-3)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", title="Decision curve analysis — test set")
    ax.legend()
    _save(fig, path)


def predicted_vs_actual(y, pred, label, path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(y, pred, s=8, alpha=0.35, color=PALETTE[0])
    lo, hi = min(np.min(y), np.min(pred)), max(np.max(y), np.max(pred))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set(xlabel=f"Actual {label}", ylabel=f"Predicted {label}", title="Predicted vs actual — held-out test set")
    _save(fig, path)


def residuals(y, pred, path):
    res = np.asarray(y) - np.asarray(pred)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.scatter(pred, res, s=8, alpha=0.35, color=PALETTE[0])
    ax1.axhline(0, color="k", ls="--", lw=1)
    ax1.set(xlabel="Predicted value", ylabel="Residual (actual − predicted)", title="Residuals vs predicted")
    sns.histplot(res, bins=50, kde=True, ax=ax2, color=PALETTE[2])
    ax2.set(xlabel="Residual", title="Residual distribution")
    _save(fig, path)


def shap_beeswarm(explanation, path, max_display=15):
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.4 * min(max_display, explanation.shape[1]) + 1.5)
    plt.title("SHAP summary (held-out test sample)")
    _save(fig, path)


def shap_bar(explanation, path, max_display=15):
    plt.figure()
    shap.plots.bar(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.4 * min(max_display, explanation.shape[1]) + 1.5)
    plt.title("Global feature importance (mean |SHAP|)")
    _save(fig, path)
