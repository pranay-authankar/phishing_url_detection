"""
Streamlit Web Application for Phishing URL Detection.

Run from the project root:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Ensure the project root is on sys.path so `from src...` works regardless of CWD
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import FEATURE_NAMES, extract_url_features, normalize_url


MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

MODEL_FILES = {
    "XGBoost": MODELS_DIR / "xgboost.joblib",
    "Random Forest": MODELS_DIR / "random_forest.joblib",
    "Decision Tree": MODELS_DIR / "decision_tree.joblib",
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
}

SAMPLE_URLS = {
    "Legitimate Example": "https://www.southbankmosaics.com",
    "Phishing (IP + Login)": "http://43.134.167.94/servicelogin?passive=1209&continue=1",
    "Phishing (Lure Keywords)": "http://paypal-verify-account.com/signin/update?id=9912",
}


@st.cache_resource
def load_model(model_name: str):
    """Load a trained scikit-learn / XGBoost model from disk (cached)."""
    model_path = MODEL_FILES.get(model_name, MODELS_DIR / "best_model.joblib")
    return joblib.load(model_path)


@st.cache_data
def load_metadata() -> dict:
    """Load saved training metadata and test metrics."""
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def build_risk_flags(features: dict[str, float | int]) -> list[str]:
    """Generate human-readable observations from the extracted URL features."""
    flags = []
    if features["is_https"] == 0:
        flags.append("Uses **HTTP** instead of **HTTPS** (unencrypted connection).")
    else:
        flags.append("Uses **HTTPS** protocol.")

    if features["is_domain_ip"] == 1:
        flags.append("Domain is a raw **IP address** instead of a registered domain name.")
    if features["has_at_symbol"] == 1:
        flags.append("Contains an **`@` symbol**, which can hide the real destination domain.")
    if features["num_obfuscated_chars"] > 0:
        flags.append(
            f"Contains **{features['num_obfuscated_chars']} percent-encoded (`%XX`)** sequence(s)."
        )
    if features["domain_num_hyphens"] >= 2:
        flags.append(
            f"Domain contains **{features['domain_num_hyphens']} hyphens**, common in lookalike domains."
        )
    if features["num_subdomains"] >= 2:
        flags.append(f"Has **{features['num_subdomains']} subdomain(s)** (excluding `www.`).")
    if features["domain_num_digits"] >= 3:
        flags.append(f"Domain contains **{features['domain_num_digits']} digits**.")
    if features["suspicious_keyword_count"] > 0:
        flags.append(
            f"Contains **{features['suspicious_keyword_count']} sensitive/lure keyword(s)** "
            "(e.g., `login`, `verify`, `account`, `update`)."
        )
    if features["domain_length"] > 35:
        flags.append(f"Domain name is unusually long (**{features['domain_length']} characters**).")
    return flags


def render_url_checker(selected_model_name: str, metadata: dict) -> None:
    """Render the interactive URL prediction tab."""
    st.subheader("Check a URL")
    st.write(
        f"Enter any website URL below. The model extracts **{len(FEATURE_NAMES)} purely lexical "
        "and security features** from the URL text alone — without visiting or downloading the webpage."
    )

    if "url_input" not in st.session_state:
        st.session_state["url_input"] = "https://www.southbankmosaics.com"

    # Quick sample buttons
    st.caption("Try a sample URL:")
    btn_cols = st.columns(len(SAMPLE_URLS))
    for col, (label, sample_url) in zip(btn_cols, SAMPLE_URLS.items()):
        if col.button(label, key=f"sample_{label}"):
            st.session_state["url_input"] = sample_url

    url_text = st.text_input(
        "Enter URL to analyze",
        key="url_input",
        placeholder="e.g., https://www.example.com",
    )

    analyze_clicked = st.button("Analyze URL", type="primary")

    if analyze_clicked or url_text.strip():
        cleaned_input = url_text.strip()
        if not cleaned_input:
            st.warning("Please enter a URL to analyze.")
            return

        normalized = normalize_url(cleaned_input)
        features = extract_url_features(cleaned_input)
        feature_df = pd.DataFrame([features], columns=FEATURE_NAMES)

        model = load_model(selected_model_name)
        pred_label = int(model.predict(feature_df)[0])
        probs = model.predict_proba(feature_df)[0]
        phishing_prob = float(probs[0])
        legit_prob = float(probs[1])

        st.markdown("---")
        st.caption(f"Normalized URL analyzed: `{normalized}` | Model: **{selected_model_name}**")

        res_col1, res_col2, res_col3 = st.columns([1.4, 1, 1])
        with res_col1:
            if pred_label == 1:
                st.success("### Prediction: LEGITIMATE URL")
            else:
                st.error("### Prediction: PHISHING URL")

        with res_col2:
            st.metric("Legitimate Probability", f"{legit_prob * 100:.2f}%")
            st.progress(legit_prob)

        with res_col3:
            st.metric("Phishing Probability", f"{phishing_prob * 100:.2f}%")
            st.progress(phishing_prob)

        st.markdown("#### Key Lexical Observations")
        for flag in build_risk_flags(features):
            st.markdown(f"- {flag}")

        with st.expander(f"View All {len(FEATURE_NAMES)} Extracted Lexical Features"):
            feat_table = pd.DataFrame(
                {"Feature": list(features.keys()), "Value": list(features.values())}
            )
            st.dataframe(feat_table, hide_index=True)

        st.info(
            "**Note on Dataset Limitations:** This model is trained on domain-level lexical and "
            "URL security features from the UCI PhiUSIIL dataset (excluding raw path length and "
            "`www.` biases). Phishing sites hosted over HTTPS on clean-looking domains remain "
            "challenging cases and should always be verified with caution."
        )


def render_model_comparison(metadata: dict) -> None:
    """Render test-set model comparison metrics and plots."""
    st.subheader("Model Comparison on Held-Out Test Set")
    comparison = metadata.get("comparison", [])
    if comparison:
        df_comp = pd.DataFrame(comparison)
        st.dataframe(
            df_comp.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "ROC_AUC": "{:.4f}",
                    "Macro_F1": "{:.4f}",
                    "Phishing_Precision": "{:.4f}",
                    "Phishing_Recall": "{:.4f}",
                    "Phishing_F1": "{:.4f}",
                    "Train_Time_Sec": "{:.2f}s",
                }
            ),
            hide_index=True,
        )

    col1, col2 = st.columns(2)
    chart_specs = [
        (col1, "05_model_comparison_metrics.png", "Test Metrics Comparison"),
        (col2, "07_roc_curves.png", "ROC Curves"),
        (col1, "06_confusion_matrices.png", "Confusion Matrices"),
        (col2, "08_feature_importance.png", "Top 15 Feature Importances"),
    ]
    for col, filename, caption in chart_specs:
        img_path = OUTPUTS_DIR / filename
        if img_path.exists():
            col.image(str(img_path), caption=caption)


def render_eda_tab() -> None:
    """Render saved Exploratory Data Analysis visuals and feature selection notes."""
    st.subheader("Exploratory Data Analysis (UCI PhiUSIIL Dataset)")
    st.write(
        "The raw dataset contains **235,795 rows** and **56 columns** (`235,370` unique URLs "
        "after deduplication). To keep predictions safe, offline, and free from target leakage, "
        "webpage HTML features and corpus-dependent features (such as `URLSimilarityIndex`, "
        "which equals `100.0` for every legitimate sample) were excluded."
    )

    col1, col2 = st.columns(2)
    eda_specs = [
        (col1, "01_class_distribution.png", "Class Distribution"),
        (col2, "02_url_length_distribution.png", "URL Length Distribution by Class"),
        (col1, "03_https_vs_label.png", "HTTPS vs. Phishing Rate"),
        (col2, "04_lexical_feature_correlation.png", "Pure URL Feature Correlations"),
    ]
    for col, filename, caption in eda_specs:
        img_path = OUTPUTS_DIR / filename
        if img_path.exists():
            col.image(str(img_path), caption=caption)


def main() -> None:
    st.set_page_config(
        page_title="Phishing URL Detection | ML Minor Project",
        page_icon="🛡️",
        layout="wide",
    )

    metadata = load_metadata()
    best_model_name = metadata.get("best_model_name", "XGBoost")

    st.title("Phishing URL Detection Using Machine Learning")
    st.caption(
        "B.Tech Minor Project | UCI PhiUSIIL Phishing URL Dataset | Pure URL Lexical Analysis"
    )

    with st.sidebar:
        st.header("Configuration")
        model_options = list(MODEL_FILES.keys())
        default_idx = model_options.index(best_model_name) if best_model_name in model_options else 0
        selected_model = st.selectbox(
            "Select Classifier",
            options=model_options,
            index=default_idx,
            help="XGBoost achieved the highest ROC-AUC and Accuracy on the test set.",
        )

        st.markdown("---")
        st.subheader("Project Summary")
        if metadata:
            st.write(f"**Best Model:** {best_model_name}")
            st.write(f"**Training URLs:** {metadata.get('train_rows', 0):,}")
            st.write(f"**Test URLs:** {metadata.get('test_rows', 0):,}")
            st.write(f"**URL Features:** {len(metadata.get('feature_names', FEATURE_NAMES))}")

    tab1, tab2, tab3 = st.tabs(
        ["URL Checker", "Model Comparison & Metrics", "Dataset & EDA"]
    )
    with tab1:
        render_url_checker(selected_model, metadata)
    with tab2:
        render_model_comparison(metadata)
    with tab3:
        render_eda_tab()


if __name__ == "__main__":
    main()
