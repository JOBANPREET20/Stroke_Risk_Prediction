from src.config import feature_names, is_classification
from src.data import load_dataset, train_test


def test_dataset_has_configured_columns(cfg):
    df = load_dataset(cfg)
    missing = set(feature_names(cfg) + [cfg["target"]["name"]]) - set(df.columns)
    assert not missing
    assert len(df) > 100


def test_target_is_valid(cfg):
    y = load_dataset(cfg)[cfg["target"]["name"]]
    assert y.notna().all()
    if is_classification(cfg):
        assert set(y.unique()) == {0, 1}


def test_no_duplicate_records(cfg):
    df = load_dataset(cfg)
    assert not df[feature_names(cfg) + [cfg["target"]["name"]]].duplicated().any()


def test_no_target_leakage(cfg):
    assert cfg["target"]["name"] not in feature_names(cfg)


def test_split_is_disjoint_and_stratified(cfg):
    X_train, X_test, y_train, y_test = train_test(cfg, load_dataset(cfg))
    assert not set(X_train.index) & set(X_test.index)
    if is_classification(cfg):
        assert abs(y_train.mean() - y_test.mean()) < 0.03
