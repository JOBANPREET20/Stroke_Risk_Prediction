import pandas as pd
import pytest

from src.data import load_dataset, split_xy
from src.predict import DEFAULT_BUNDLE, load_bundle, predict

pytestmark = pytest.mark.skipif(not DEFAULT_BUNDLE.exists(), reason="model not trained yet (run `make train`)")


def test_bundle_predicts_valid_outputs(cfg):
    bundle = load_bundle()
    X, _ = split_xy(cfg, load_dataset(cfg))
    out = predict(bundle, X.head(25))
    assert len(out) == 25
    if cfg["task"] == "classification":
        assert out["probability"].between(0, 1).all()
        assert 0 < bundle["threshold"] < 1


def test_final_model_beats_dummy_baseline(cfg, root):
    df = pd.read_csv(root / "reports" / "test_metrics.csv")
    metric = cfg["evaluation"]["primary_metric"]
    final = df[(df.model == "final") & (df.metric == metric)].value.item()
    dummy = df[(df.model == "dummy") & (df.metric == metric)].value.item()
    assert final > dummy if metric in ("roc_auc", "r2") else final < dummy
