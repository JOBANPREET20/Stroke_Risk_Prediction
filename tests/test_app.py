import pytest
from streamlit.testing.v1 import AppTest

from src.predict import DEFAULT_BUNDLE


@pytest.mark.skipif(not DEFAULT_BUNDLE.exists(), reason="model not trained yet")
def test_prediction_page_runs(root):
    at = AppTest.from_file(str(root / "app.py"), default_timeout=180).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("prediction-result" in m.value for m in at.markdown if m.value.startswith("<div"))
