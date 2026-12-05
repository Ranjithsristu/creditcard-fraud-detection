"""Streamlit interface for the credit-card fraud model."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "creditcard_fraud_model.json"
METADATA_PATH = ROOT / "model_metadata.json"

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python train_model.py` first."
        )
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model metadata not found. Retrain using the updated train_model.py."
        )

    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    metadata = json.loads(METADATA_PATH.read_text())
    return model, metadata


def prepare_input(data: pd.DataFrame, expected_features):
    missing = [c for c in expected_features if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    features = data.loc[:, expected_features].copy()
    for column in features.columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    if features.isna().any().any():
        bad = features.columns[features.isna().any()].tolist()
        raise ValueError(
            "Some required features contain missing or non-numeric values: "
            f"{bad}. Please clean the CSV and upload it again."
        )
    return features


st.title("💳 Credit Card Fraud Detection")
st.caption(
    "Upload transaction records to receive model-based fraud risk estimates. "
    "Predictions are decision-support signals, not proof of fraud."
)

try:
    model, metadata = load_artifacts()
except Exception as error:
    st.error(str(error))
    st.stop()

expected_features = metadata.get("features") or model.get_booster().feature_names
threshold = float(metadata.get("threshold", 0.5))

with st.sidebar:
    st.header("Prediction settings")
    st.metric("Decision threshold", f"{threshold:.3f}")
    st.caption(
        "The threshold was selected on validation data during model training. "
        "Retrain the model to change it."
    )

uploaded_file = st.file_uploader("Upload transaction CSV", type=["csv"])

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
        if data.empty:
            st.warning("The uploaded CSV contains no rows.")
            st.stop()

        features = prepare_input(data, expected_features)
        probabilities = model.predict_proba(features)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        results = data.copy()
        results["Fraud Probability"] = probabilities.round(6)
        results["Prediction"] = [
            "Potential fraud" if value == 1 else "Likely legitimate"
            for value in predictions
        ]

        st.subheader("Prediction summary")
        fraud_count = int(predictions.sum())
        total_count = len(predictions)
        legitimate_count = total_count - fraud_count

        c1, c2, c3 = st.columns(3)
        c1.metric("Total transactions", f"{total_count:,}")
        c2.metric("Potential fraud", f"{fraud_count:,}")
        c3.metric("Likely legitimate", f"{legitimate_count:,}")

        st.progress(fraud_count / total_count if total_count else 0)
        st.dataframe(results, use_container_width=True, hide_index=True)

        csv_bytes = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download prediction results",
            data=csv_bytes,
            file_name="fraud_predictions.csv",
            mime="text/csv",
        )

        # If the uploaded CSV includes ground-truth Class labels, show
        # evaluation metrics. These labels are not used to make predictions.
        if "Class" in data.columns:
            st.subheader("Evaluation (uploaded file includes Class labels)")
            y_true = pd.to_numeric(data["Class"], errors="coerce")
            if y_true.isna().any() or not set(y_true.unique()).issubset({0, 1}):
                st.warning("Class labels must contain only numeric 0 and 1.")
            else:
                y_true = y_true.astype(int)
                st.caption(
                    "These metrics compare predictions with the supplied labels. "
                    "Do not use an evaluation file as an unlabeled production batch."
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy", f"{accuracy_score(y_true, predictions):.3f}")
                m2.metric("Precision", f"{precision_score(y_true, predictions, zero_division=0):.3f}")
                m3.metric("Recall", f"{recall_score(y_true, predictions, zero_division=0):.3f}")
                m4.metric("F1-score", f"{f1_score(y_true, predictions, zero_division=0):.3f}")
                st.write("Confusion matrix (rows = actual, columns = predicted)")
                st.dataframe(
                    pd.DataFrame(
                        confusion_matrix(y_true, predictions),
                        index=["Actual legitimate", "Actual fraud"],
                        columns=["Predicted legitimate", "Predicted fraud"],
                    )
                )

    except Exception as error:
        st.error(f"Could not process this file: {error}")
