from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "bankruptcy_pipeline.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
METADATA_PATH = ROOT / "models" / "metadata.json"
DEMO_PATH = ROOT / "reports" / "demo_samples.csv"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"

st.set_page_config(page_title="Company Risk Analyzer", page_icon="📊", layout="wide")
st.title("Company Bankruptcy Risk Analyzer")
st.caption("Machine-learning demonstration using the UCI Polish Companies Bankruptcy dataset")

required_files = [MODEL_PATH, METRICS_PATH, METADATA_PATH]
missing_files = [path.name for path in required_files if not path.exists()]
if missing_files:
    st.error("Model files are missing. Run `python train_model.py --data data/1year.arff` first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

model = load_model()
metrics = load_json(METRICS_PATH)
metadata = load_json(METADATA_PATH)
feature_names = metadata["feature_names"]
threshold = float(metadata["decision_threshold"])

# Dashboard summary
st.subheader("Model overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Selected model", metrics["selected_model"])
c2.metric("Test ROC-AUC", f"{metrics['test_roc_auc']:.3f}")
c3.metric("Test PR-AUC", f"{metrics['test_pr_auc']:.3f}")
c4.metric("Test recall", f"{metrics['test_recall']:.3f}")
st.info(
    f"The model was evaluated on {metrics['test_rows']:,} held-out records, "
    f"including {metrics['test_bankrupt_rows']:,} bankrupt records. "
    "The score shown below is a model score, not a calibrated real-world probability."
)

analyze_tab, performance_tab, about_tab = st.tabs(
    ["Analyze a company", "Model performance", "About the project"]
)

with analyze_tab:
    st.subheader("Analyze financial ratios")
    st.write("Use one of the anonymized held-out examples or upload a CSV with the 64 financial-ratio columns.")
    mode = st.radio("Input source", ["Demo record", "Upload CSV"], horizontal=True)
    input_frame = None

    if mode == "Demo record":
        if DEMO_PATH.exists():
            demo = pd.read_csv(DEMO_PATH)
            if len(demo) > 0:
                selected_row = st.selectbox(
                    "Choose an anonymized test-set example",
                    options=list(range(len(demo))),
                    format_func=lambda value: f"Demonstration record {value + 1}",
                )
                input_frame = demo.iloc[[selected_row]][feature_names]
                with st.expander("View input financial ratios"):
                    st.dataframe(input_frame.T.rename(columns={input_frame.index[0]: "Value"}), use_container_width=True)
            else:
                st.warning("No demo rows found. Retrain the model to generate examples.")
        else:
            st.warning("Demo rows not found. Retrain the model to generate examples.")
    else:
        uploaded = st.file_uploader("Upload CSV (one or more rows; include the 64 feature columns)", type=["csv"])
        if uploaded is not None:
            candidate = pd.read_csv(uploaded)
            missing_columns = [name for name in feature_names if name not in candidate.columns]
            if missing_columns:
                st.error(f"Your CSV is missing {len(missing_columns)} required columns. First missing columns: {missing_columns[:8]}")
            else:
                input_frame = candidate[feature_names].apply(pd.to_numeric, errors="coerce")
                st.success(f"Loaded {len(input_frame)} record(s). Extra CSV columns will be ignored.")

    if input_frame is not None:
        if st.button("Analyze company", type="primary"):
            scores = model.predict_proba(input_frame)[:, 1]
            output = input_frame.copy()
            output.insert(0, "model_score", scores)
            output.insert(1, "risk_band", ["Elevated model risk" if score >= threshold else "Lower model risk" for score in scores])
            st.subheader("Prediction result")
            for row_index, score in enumerate(scores):
                left, right = st.columns([2, 3])
                with left:
                    st.metric(f"Record {row_index + 1} model score", f"{score:.1%}")
                    if score >= threshold:
                        st.error("Elevated model risk")
                    else:
                        st.success("Lower model risk")
                with right:
                    st.write(f"Model decision threshold: **{threshold:.1%}**")
                    st.write("A score above the threshold is classified as elevated risk by this model.")
            st.caption("This is an educational model output, not investment, lending, or legal advice. Scores are not calibrated probabilities and should not be used for real financial decisions.")
            st.download_button(
                "Download prediction results CSV",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="bankruptcy_predictions.csv",
                mime="text/csv",
            )
            with st.expander("View complete prediction table"):
                st.dataframe(output, use_container_width=True)

with performance_tab:
    st.subheader("Held-out test performance")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Precision", f"{metrics['test_precision']:.3f}")
    metric_cols[1].metric("Recall", f"{metrics['test_recall']:.3f}")
    metric_cols[2].metric("F1 score", f"{metrics['test_f1']:.3f}")
    metric_cols[3].metric("Accuracy", f"{metrics['test_accuracy']:.3f}")
    st.write("The test set was kept separate from model selection and threshold tuning.")
    image_cols = st.columns(2)
    for col, filename, title in [
        (image_cols[0], "confusion_matrix.png", "Confusion matrix"),
        (image_cols[1], "precision_recall_curve.png", "Precision–recall curve"),
    ]:
        image_path = ROOT / "reports" / filename
        if image_path.exists():
            with col:
                st.markdown(f"**{title}**")
                st.image(str(image_path), use_container_width=True)
    if IMPORTANCE_PATH.exists():
        importance = pd.read_csv(IMPORTANCE_PATH).head(15)
        st.markdown("**Top global model inputs**")
        st.caption("These are global model importance scores, not explanations for an individual company's prediction.")
        st.bar_chart(importance.set_index("feature")["importance"])
        st.dataframe(importance, use_container_width=True)

with about_tab:
    st.subheader("Project details")
    st.markdown(
        """
        **Problem:** Estimate whether a company is at risk of bankruptcy using historical financial ratios.

        **Dataset:** Polish Companies Bankruptcy, UCI Machine Learning Repository, `1year.arff`.

        **Target:** `class = 1` means bankrupt; `class = 0` means non-bankrupt.

        **Forecast horizon:** The 1st-year financial ratios are paired with a class label indicating bankruptcy status after five years.

        **Scope limitation:** This dataset contains financial ratios, not stock prices, trading volume, or market capitalization. Market indicators are therefore not part of this trained model.

        **Responsible use:** This is an academic demonstration trained on historical Polish company data. It is not a production credit-risk system.
        """
    )
    st.markdown("**Selected algorithm:** " + metrics["selected_model"])
    st.markdown("**Threshold chosen on validation data:** " + f"{threshold:.4f}")
    st.markdown("**Dataset source:** [UCI Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data)")
