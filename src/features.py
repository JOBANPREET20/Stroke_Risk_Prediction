from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import categorical_features, numeric_features


def build_preprocessor(cfg):
    """Median imputation + standardisation for numeric columns, mode imputation + one-hot for categoricals."""
    transformers = [
        (
            "num",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            numeric_features(cfg),
        )
    ]
    if categorical_features(cfg):
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features(cfg),
            )
        )
    return ColumnTransformer(transformers, verbose_feature_names_out=False)
