"""Model-agnostic SHAP explanations computed in the original (human-readable) feature space."""
import threading

import numpy as np
import pandas as pd
import shap

from .config import feature_labels, feature_names

PLOT_LOCK = threading.Lock()  # module-level so every Streamlit session/rerun shares it (pyplot state is global)


class RawFeatureCodec:
    """Encodes raw feature frames (with string categories) as float arrays for SHAP maskers, and back."""

    def __init__(self, cfg, X):
        self.columns = feature_names(cfg)
        self.categories = {}
        for f in cfg["features"]:
            if f["dtype"] != "categorical":
                continue
            options = f.get("options") or []
            options = options.values() if isinstance(options, dict) else options
            seen = set(X[f["name"]].dropna().astype(str)) | {str(o) for o in options}
            self.categories[f["name"]] = sorted(seen)

    def encode(self, X):
        out = X[self.columns].copy()
        for c, cats in self.categories.items():
            mapping = {v: i for i, v in enumerate(cats)}
            out[c] = out[c].map(lambda v: mapping.get(str(v), np.nan) if pd.notna(v) else np.nan)
        return out.astype(float).to_numpy()

    def decode(self, arr):
        df = pd.DataFrame(np.asarray(arr, dtype=float), columns=self.columns)
        for c, cats in self.categories.items():
            df[c] = df[c].map(lambda v: cats[int(v)] if pd.notna(v) else np.nan).astype(object)
        return df


def build_explainer(model, cfg, background):
    codec = RawFeatureCodec(cfg, background)
    if cfg["task"] == "classification":
        fn = lambda arr: model.predict_proba(codec.decode(arr))[:, 1]  # noqa: E731
    else:
        fn = lambda arr: model.predict(codec.decode(arr))  # noqa: E731
    labels = feature_labels(cfg)
    masker = shap.maskers.Independent(codec.encode(background), max_samples=len(background))
    explainer = shap.PermutationExplainer(fn, masker, feature_names=[labels[c] for c in codec.columns], seed=cfg["seed"])
    return explainer, codec


def explain(model, cfg, background, X, explainer=None):
    if explainer is None:
        explainer, codec = build_explainer(model, cfg, background)
    else:
        explainer, codec = explainer
    d = len(codec.columns)
    explanation = explainer(codec.encode(X), max_evals=4 * d + 2, silent=True)
    explanation.display_data = X[codec.columns].to_numpy()
    return explanation
