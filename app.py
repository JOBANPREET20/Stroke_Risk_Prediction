"""Interactive Streamlit front-end for the trained model (all settings come from config.yaml)."""
import json
import threading
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from streamlit_option_menu import option_menu

from src.config import load_config
from src.data import load_dataset
from src.explain import build_explainer, explain
from src.predict import DEFAULT_BUNDLE, load_bundle, predict

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / "reports" / "figures"


@st.cache_resource
def _load_bundle(mtime):
    return load_bundle()


def get_bundle():
    return _load_bundle(DEFAULT_BUNDLE.stat().st_mtime)  # reload after retraining


CFG = get_bundle().get("config") or load_config()  # the bundle carries the config it was trained with
THEME = CFG["theme"]
PLOT_LOCK = threading.Lock()  # pyplot's current-figure state is shared across sessions
CLASSIFICATION = CFG["task"] == "classification"

st.set_page_config(page_title=CFG["title"], page_icon=CFG["icon"], layout="wide", initial_sidebar_state="expanded")
st.markdown(
    f"""
<style>
    .main .block-container {{ padding-top: 1rem; }}
    .main-header {{
        font-size: 2.3rem; font-weight: 700; color: white; text-align: center; padding: 1rem;
        border-radius: 10px; margin-bottom: 1.2rem; box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        background: linear-gradient(135deg, {THEME['primary']} 0%, {THEME['secondary']} 100%);
    }}
    .sub-header {{
        font-size: 1.5rem; color: {THEME['primary']}; border-bottom: 2px solid {THEME['secondary']};
        padding-bottom: 0.3rem; margin: 1rem 0 0.8rem 0;
    }}
    .explanation-box {{
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%); padding: 1rem 1.2rem; border-radius: 10px;
        margin-bottom: 1rem; border-left: 5px solid {THEME['primary']}; color: #2d3436;
    }}
    .prediction-result {{
        font-size: 1.5rem; font-weight: bold; padding: 1.2rem; border-radius: 10px; margin-top: 1rem;
        text-align: center; color: #2d3436; box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }}
    .bad-result {{ background: linear-gradient(135deg, #ff9a9e 0%, #fad0c4 100%); }}
    .good-result {{ background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%); }}
    .value-result {{ background: linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%); }}
    .stButton button {{
        background: linear-gradient(135deg, {THEME['primary']} 0%, {THEME['secondary']} 100%); color: white;
        font-weight: bold; border: none; padding: 0.6rem 2rem; border-radius: 2rem;
    }}
    .stButton button:hover {{ color: white; transform: translateY(-2px); }}
</style>
""",
    unsafe_allow_html=True,
)


def get_explainer():
    return _build_explainer(DEFAULT_BUNDLE.stat().st_mtime)


@st.cache_resource
def _build_explainer(mtime):
    bundle = get_bundle()
    return build_explainer(bundle["model"], CFG, bundle["background"])


def get_metrics():  # uncached: must match the (mtime-reloaded) bundle after retraining
    path = ROOT / "reports" / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def get_dataset():  # uncached: cheap, and must follow the reloaded bundle's config
    return load_dataset(CFG)


def header(text):
    st.markdown(f'<div class="main-header">{text}</div>', unsafe_allow_html=True)


def subheader(text):
    st.markdown(f'<div class="sub-header">{text}</div>', unsafe_allow_html=True)


def figure(name, caption=None):
    path = FIGS / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def render_input(feature):
    if feature["widget"] == "number":
        return st.number_input(
            feature["label"], min_value=feature["min"], max_value=feature["max"], value=feature["value"],
            step=feature["step"], format=feature.get("format"), key=feature["name"],
        )
    options = feature["options"]
    if isinstance(options, dict):
        return options[st.selectbox(feature["label"], list(options), key=feature["name"])]
    return st.selectbox(feature["label"], options, index=feature.get("index", 0), key=feature["name"])


def render_form():
    values = {}
    groups = list(dict.fromkeys(f.get("group") for f in CFG["features"]))
    containers = st.tabs(groups) if groups != [None] else [st.container()]
    for group, container in zip(groups, containers):
        with container:
            cols = st.columns(3)
            for i, feature in enumerate([f for f in CFG["features"] if f.get("group") == group]):
                with cols[i % 3]:
                    values[feature["name"]] = render_input(feature)
    return pd.DataFrame([values])[[f["name"] for f in CFG["features"]]]


def prediction_page():
    header(f"{CFG['icon']} {CFG['title']}")
    metrics = get_metrics()
    model_name = metrics.get("best_model_name", "the selected model")
    st.markdown(
        f'<div class="explanation-box">{CFG["tagline"]}<br>Predictions come from a <b>{model_name}</b> selected '
        "by repeated cross-validation after Bayesian hyper-parameter tuning. Fill in the details and click "
        "<b>Predict</b>.</div>",
        unsafe_allow_html=True,
    )
    bundle = get_bundle()
    input_df = render_form()
    if st.button("Predict"):
        st.session_state["last_input"] = input_df
    if "last_input" not in st.session_state:
        return
    if not input_df.equals(st.session_state["last_input"]):
        st.warning("Inputs changed since the last prediction. Click **Predict** to update the result below.")
    input_df = st.session_state["last_input"]
    result = predict(bundle, input_df).iloc[0]
    app = CFG["app"]
    if CLASSIFICATION:
        positive = bool(result["prediction"])
        css = "good-result" if positive == app["positive_is_good"] else "bad-result"
        message = app["positive_text"] if positive else app["negative_text"]
        st.markdown(f'<div class="prediction-result {css}">{message}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric(f"{app['proba_label']} (calibrated)", f"{result['probability']:.1%}")
        c2.metric("Decision threshold", f"{bundle['threshold']:.1%}",
                  help="Chosen on out-of-fold training predictions (" + CFG["evaluation"]["threshold_strategy"] + ").")
        st.progress(float(result["probability"]))
    else:
        st.markdown(
            f'<div class="prediction-result value-result">{CFG["target"]["label"]}: '
            f'{app["value_prefix"]}{result["prediction"]:,.0f}{app["value_suffix"]}</div>',
            unsafe_allow_html=True,
        )
        rmse = metrics.get("final_test_metrics", {}).get("rmse", {}).get("value")
        if rmse:
            st.caption(f"Typical error on held-out data (RMSE): ±{app['value_prefix']}{rmse:,.0f}")

    subheader("Why this prediction? (SHAP)")
    with st.spinner("Computing SHAP explanation..."):
        explanation = explain(bundle["model"], CFG, bundle["background"], input_df, explainer=get_explainer())
    with PLOT_LOCK:
        fig = plt.figure()
        shap.plots.waterfall(explanation[0], max_display=12, show=False)
        st.pyplot(fig)
        plt.close(fig)
    st.caption("Red bars push the prediction up, blue bars push it down, relative to the average prediction.")


def comparison_page():
    header("📈 Model Comparison & Evaluation")
    metrics = get_metrics()
    if metrics:
        st.markdown(
            f'<div class="explanation-box">{len(CFG["models"])} models were tuned with Optuna '
            f'({metrics["n_trials"]} trials each) and compared with {metrics["cv"]} cross-validation. '
            f'The best model, <b>{metrics["best_model_name"]}</b>, was then evaluated once on an untouched test set '
            f'(n={metrics["n_test"]}) with 95% bootstrap confidence intervals.</div>',
            unsafe_allow_html=True,
        )
    results = ROOT / "reports" / "results.md"
    if results.exists():
        st.markdown(results.read_text(encoding="utf-8").split("\n", 2)[2])
    subheader("Figures")
    figure("cv_model_comparison.png")
    names = (["roc_curves.png", "pr_curves.png", "calibration.png", "confusion_matrix.png", "decision_curve.png"]
             if CLASSIFICATION else ["predicted_vs_actual.png", "residuals.png"])
    cols = st.columns(2)
    for i, name in enumerate(n for n in names if (FIGS / n).exists()):
        with cols[i % 2]:
            figure(name)


def explainability_page():
    header("🔍 Explainability")
    st.markdown(
        '<div class="explanation-box">SHAP (SHapley Additive exPlanations) values are computed with a '
        "model-agnostic permutation explainer in the original feature space, so they describe the full deployed "
        "pipeline (preprocessing, model and calibration).</div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        figure("shap_importance.png")
    with c2:
        figure("shap_summary.png")


def data_page():
    header("🗂️ Dataset")
    df = get_dataset()
    st.markdown(
        f'<div class="explanation-box"><b>{CFG["data"]["name"]}</b> — {df.shape[0]:,} rows, '
        f'{len(CFG["features"])} features. <a href="{CFG["data"]["url"]}" target="_blank">Source</a></div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        figure("target_distribution.png")
    with c2:
        figure("missing_values.png")
    figure("correlation.png")
    subheader("Preview")
    st.dataframe(df.head(200), width="stretch")
    with st.expander("Summary statistics"):
        st.dataframe(df.describe(include="all").T, width="stretch")


def model_card_page():
    header("📄 Model Card")
    card = ROOT / "docs" / "MODEL_CARD.md"
    st.markdown(card.read_text(encoding="utf-8") if card.exists() else "Model card not found.")


PAGES = {
    "Prediction": (CFG["theme"]["menu_icon"], prediction_page),
    "Model Comparison": ("bar-chart-line", comparison_page),
    "Explainability": ("lightbulb", explainability_page),
    "Dataset": ("table", data_page),
    "Model Card": ("file-earmark-text", model_card_page),
}

with st.sidebar:
    selected = option_menu(
        CFG["title"], list(PAGES), icons=[icon for icon, _ in PAGES.values()], menu_icon="cpu", default_index=0
    )

PAGES[selected][1]()
