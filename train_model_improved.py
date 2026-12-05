"""Train and evaluate the credit-card fraud XGBoost model.

Expected input: creditcard/creditcard_2023.csv
Target column: Class (0 = legitimate, 1 = fraud)
"""
import json
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "creditcard" / "creditcard_2023.csv"
MODEL_PATH = ROOT / "creditcard_fraud_model.json"
METADATA_PATH = ROOT / "model_metadata.json"
RANDOM_STATE = 42
TARGET = "Class"
DROP_COLUMNS = ["id", "Time"]


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Place creditcard_2023.csv inside a folder named 'creditcard'."
        )

    data = pd.read_csv(path)
    if data.empty:
        raise ValueError("The dataset is empty.")
    if TARGET not in data.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing.")

    return data


def prepare_features(data: pd.DataFrame):
    y = pd.to_numeric(data[TARGET], errors="raise").astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target column 'Class' must contain only 0 and 1.")

    X = data.drop(columns=[TARGET, *DROP_COLUMNS], errors="ignore").copy()
    X = X.apply(pd.to_numeric, errors="coerce")

    if X.empty:
        raise ValueError("No usable feature columns were found.")
    if X.isna().any().any():
        bad_columns = X.columns[X.isna().any()].tolist()
        raise ValueError(
            "Features contain missing or non-numeric values in: "
            f"{bad_columns}. Clean these columns before training."
        )
    if y.nunique() != 2:
        raise ValueError("Training requires both classes: 0 and 1.")

    return X, y


def choose_threshold(y_true, probabilities):
    """Choose an F1-maximizing threshold on validation data only."""
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )
    if len(thresholds) == 0:
        return 0.5

    # precision/recall contain one extra terminal point.
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )
    return float(thresholds[int(f1_values.argmax())])


def main():
    data = load_data(DATA_PATH)
    X, y = prepare_features(data)

    # Keep the test set untouched until final evaluation.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    # Compute class weighting from training data only. It is 1.0 for a
    # balanced dataset and increases the positive-class weight if needed.
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    scale_pos_weight = negatives / max(positives, 1)

    model = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )

    print("Training XGBoost model...")
    model.fit(X_train, y_train)

    valid_probabilities = model.predict_proba(X_valid)[:, 1]
    threshold = choose_threshold(y_valid, valid_probabilities)

    # Evaluate once on the untouched test split using the validation threshold.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    print("\nChosen threshold (validation set):", round(threshold, 4))
    print("\nTest metrics")
    print("Accuracy:", round(accuracy_score(y_test, test_predictions), 4))
    print("Precision:", round(precision_score(y_test, test_predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, test_predictions, zero_division=0), 4))
    print("F1-score:", round(f1_score(y_test, test_predictions, zero_division=0), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, test_probabilities), 4))
    print("PR-AUC:", round(average_precision_score(y_test, test_probabilities), 4))
    print("\nClassification report:\n",
          classification_report(y_test, test_predictions, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, test_predictions))

    model.save_model(str(MODEL_PATH))
    metadata = {
        "threshold": threshold,
        "features": X.columns.tolist(),
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "test_rows": int(len(X_test)),
        "class_weight_ratio": float(scale_pos_weight),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
