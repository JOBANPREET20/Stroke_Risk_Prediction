import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path or os.environ.get("PROJECT_CONFIG", ROOT / "config.yaml"))
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def is_classification(cfg):
    return cfg["task"] == "classification"


def feature_names(cfg):
    return [f["name"] for f in cfg["features"]]


def numeric_features(cfg):
    return [f["name"] for f in cfg["features"] if f["dtype"] == "numeric"]


def categorical_features(cfg):
    return [f["name"] for f in cfg["features"] if f["dtype"] == "categorical"]


def feature_labels(cfg):
    return {f["name"]: f["label"] for f in cfg["features"]}
