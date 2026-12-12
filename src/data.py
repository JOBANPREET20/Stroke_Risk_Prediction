import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ROOT, feature_names, is_classification


def load_dataset(cfg):
    df = pd.read_csv(ROOT / cfg["data"]["path"])
    target = cfg["target"]["name"]
    if cfg["target"].get("mapping"):
        df[target] = df[target].map(cfg["target"]["mapping"])
    df = df.dropna(subset=[target])
    df = df.drop_duplicates().reset_index(drop=True)  # exact duplicate records (all CSV columns)
    if is_classification(cfg):
        df[target] = df[target].astype(int)
    return df


def split_xy(cfg, df):
    return df[feature_names(cfg)], df[cfg["target"]["name"]]


def train_test(cfg, df):
    X, y = split_xy(cfg, df)
    return train_test_split(
        X,
        y,
        test_size=cfg["evaluation"]["test_size"],
        random_state=cfg["seed"],
        stratify=y if is_classification(cfg) else None,
    )
