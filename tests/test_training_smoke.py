from src.train import main


def test_fast_training_run_produces_artifacts(tmp_path):
    summary = main(["--fast", "--output-dir", str(tmp_path)])
    assert (tmp_path / "saved_models" / "model_bundle.joblib").exists()
    assert (tmp_path / "reports" / "results.md").exists()
    assert (tmp_path / "reports" / "figures" / "shap_summary.png").exists()
    assert summary["best_model"] != "dummy"
