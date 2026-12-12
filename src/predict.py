"""Load the trained model bundle and make predictions."""
import joblib
import pandas as pd

from .config import ROOT

DEFAULT_BUNDLE = ROOT / "saved_models" / "model_bundle.joblib"


def load_bundle(path=None):
    return joblib.load(path or DEFAULT_BUNDLE)


def predict(bundle, X: pd.DataFrame):
    X = X[bundle["features"]]
    if bundle["task"] == "classification":
        proba = bundle["model"].predict_proba(X)[:, 1]
        return pd.DataFrame({"probability": proba, "prediction": (proba >= bundle["threshold"]).astype(int)})
    return pd.DataFrame({"prediction": bundle["model"].predict(X)})
