from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier

from src.data_utils import load_arff_dataset

ROOT = Path(__file__).resolve().parent


def build_models():
    """Pipelines keep imputation/scaling inside each training fold/split."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    class_weight="balanced", max_iter=3000, solver="liblinear", random_state=42
                )),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("model", RandomForestClassifier(
                    n_estimators=350,
                    class_weight="balanced_subsample",
                    min_samples_leaf=2,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=42,
                )),
            ]
        ),
        "Extra Trees": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("model", ExtraTreesClassifier(
                    n_estimators=350,
                    class_weight="balanced",
                    min_samples_leaf=2,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=42,
                )),
            ]
        ),
    }


def choose_f1_threshold(y_true, probabilities):
    """Choose a decision threshold using validation data, never the test data."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1_values = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.nanargmax(f1_values))])


def get_feature_importance(fitted_pipeline, original_feature_names):
    imputer = fitted_pipeline.named_steps["imputer"]
    expanded_names = imputer.get_feature_names_out(original_feature_names)
    estimator = fitted_pipeline.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        scores = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        scores = np.abs(np.ravel(estimator.coef_))
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    result = pd.DataFrame({"feature": expanded_names, "importance": scores})
    return result.sort_values("importance", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Train company bankruptcy prediction models.")
    parser.add_argument(
        "--data", default="data/1year.arff",
        help="Path to the UCI 1year.arff dataset (default: data/1year.arff)",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    X, y = load_arff_dataset(data_path)
    print(f"Loaded dataset: {X.shape[0]:,} rows x {X.shape[1]} financial ratios")
    print("Class counts (0 = non-bankrupt, 1 = bankrupt):")
    print(y.value_counts().sort_index().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )

    ROOT.joinpath("models").mkdir(exist_ok=True)
    ROOT.joinpath("reports").mkdir(exist_ok=True)

    validation_results = []
    best_name = None
    best_ap = -1.0

    # A simple majority-class model is included as a baseline.
    baseline = DummyClassifier(strategy="prior")
    baseline.fit(X_fit, y_fit)
    baseline_probabilities = baseline.predict_proba(X_val)[:, 1]
    baseline_ap = average_precision_score(y_val, baseline_probabilities)
    validation_results.append({"model": "Dummy baseline", "validation_pr_auc": baseline_ap})

    fitted_candidates = {}
    for name, pipeline in build_models().items():
        print(f"Training {name}...")
        pipeline.fit(X_fit, y_fit)
        val_probabilities = pipeline.predict_proba(X_val)[:, 1]
        val_ap = average_precision_score(y_val, val_probabilities)
        validation_results.append({"model": name, "validation_pr_auc": val_ap})
        fitted_candidates[name] = pipeline
        print(f"  Validation PR-AUC: {val_ap:.4f}")
        if val_ap > best_ap:
            best_name, best_ap = name, val_ap

    # Select on validation PR-AUC, tune the threshold on validation, then refit on all training rows.
    selected_pipeline = fitted_candidates[best_name]
    validation_probabilities = selected_pipeline.predict_proba(X_val)[:, 1]
    decision_threshold = choose_f1_threshold(y_val, validation_probabilities)
    selected_pipeline.fit(X_train, y_train)

    test_probabilities = selected_pipeline.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= decision_threshold).astype(int)

    metrics = {
        "selected_model": best_name,
        "validation_pr_auc": float(best_ap),
        "decision_threshold": float(decision_threshold),
        "test_rows": int(len(y_test)),
        "test_bankrupt_rows": int(y_test.sum()),
        "test_non_bankrupt_rows": int((y_test == 0).sum()),
        "test_accuracy": float(accuracy_score(y_test, test_predictions)),
        "test_precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "test_f1": float(f1_score(y_test, test_predictions, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "test_pr_auc": float(average_precision_score(y_test, test_probabilities)),
        "positive_class_definition": "1 = bankrupt; 0 = non-bankrupt",
    }

    joblib.dump(selected_pipeline, ROOT / "models" / "bankruptcy_pipeline.joblib")
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(validation_results).to_csv(
        ROOT / "reports" / "validation_model_comparison.csv", index=False
    )

    feature_importance = get_feature_importance(selected_pipeline, list(X.columns))
    feature_importance.to_csv(ROOT / "reports" / "feature_importance.csv", index=False)

    # These anonymized rows are held out from training and are used only as app demo inputs.
    X_test.head(5).to_csv(ROOT / "reports" / "demo_samples.csv", index=False)
    metadata = {
        "feature_names": list(X.columns),
        "selected_model": best_name,
        "decision_threshold": decision_threshold,
        "dataset_file": data_path.name,
        "target_column": "class",
        "target_mapping": {"0": "Non-bankrupt", "1": "Bankrupt"},
        "notes": "The displayed model score is not a calibrated real-world bankruptcy probability.",
    }
    (ROOT / "models" / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    # Confusion matrix.
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, test_predictions, labels=[0, 1]),
        display_labels=["Non-bankrupt", "Bankrupt"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Held-out Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Precision-recall curve is especially informative for the imbalanced target.
    precision, recall, _ = precision_recall_curve(y_test, test_probabilities)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(recall, precision, label=f"{best_name} (AP={metrics['test_pr_auc']:.3f})")
    ax.axhline(float(y_test.mean()), linestyle="--", label="Test-set prevalence baseline")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curve (Held-out Test Set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    if not feature_importance.empty:
        top = feature_importance.head(15).sort_values("importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top["feature"], top["importance"])
        ax.set_xlabel("Importance score (model-dependent)")
        ax.set_title("Top 15 Global Model Inputs")
        fig.tight_layout()
        fig.savefig(ROOT / "reports" / "top_features.png", dpi=160)
        plt.close(fig)

    print("\nSelected model:", best_name)
    print("Decision threshold:", round(decision_threshold, 4))
    print("\nHeld-out test metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print("\nClassification report:")
    print(classification_report(y_test, test_predictions, target_names=["Non-bankrupt", "Bankrupt"], zero_division=0))
    print("\nSaved model, metadata, demo rows and report figures.")


if __name__ == "__main__":
    main()
