
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGET = "cancelled"
FP_COST = 15.0
FN_COST = 100.0
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "order_hour",
    "order_day_of_week",
    "order_month",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    timestamp = pd.to_datetime(
        frame["order_ts"], errors="coerce"
    )

    frame["order_hour"] = timestamp.dt.hour
    frame["order_day_of_week"] = timestamp.dt.day_of_week
    frame["order_month"] = timestamp.dt.month
    frame["is_weekend"] = (
        timestamp.dt.dayofweek.isin([5, 6]).astype(float)
    )

    return frame


def make_preprocessor() -> ColumnTransformer:

    numeric = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )
            ),
            ("scaler", StandardScaler()),
        ]
    )

    categorical = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def business_cost(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float
):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = fp * FP_COST + fn * FN_COST

    return float(cost), int(tn), int(fp), int(fn), int(tp)


def choose_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray
):

    thresholds = np.unique(
        np.r_[np.arange(0.02, 0.81, 0.01), 0.5]
    )

    rows = []

    for threshold in thresholds:

        cost, tn, fp, fn, tp = business_cost(
            y_true,
            probabilities,
            float(threshold)
        )

        rows.append(
            {
                "threshold": float(threshold),
                "total_cost_inr": cost,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

    results = pd.DataFrame(rows).sort_values(
        ["total_cost_inr", "threshold"],
        ascending=[True, False]
    )

    return results.iloc[0].to_dict(), results


def main():

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Expected data/train.csv and data/test.csv"
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # Generate time features BEFORE column validation
    train = add_time_features(train)
    test = add_time_features(test)

    # Validate required columns
    required = set(FEATURES + ["order_ts", TARGET])

    missing_train = required - set(train.columns)
    missing_test = required - set(test.columns)

    if missing_train:
        raise ValueError(
            f"Training data is missing required columns: "
            f"{sorted(missing_train)}"
        )

    if missing_test:
        raise ValueError(
            f"Test data is missing required columns: "
            f"{sorted(missing_test)}"
        )

    # Validate timestamp parsing
    if train["order_ts"].isna().all():
        raise ValueError("All training timestamps are invalid.")

    if test["order_ts"].isna().all():
        raise ValueError("All test timestamps are invalid.")

    # Prepare features and target
    X = train[FEATURES]
    y = train[TARGET].astype(int)

    X_test = test[FEATURES]
    y_test = test[TARGET].astype(int)

    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Candidate models
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    # Optional XGBoost experiment
    try:
        from xgboost import XGBClassifier

        negative_count = int((y_fit == 0).sum())
        positive_count = int((y_fit == 1).sum())

        models["XGBoost"] = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="aucpr",
            scale_pos_weight=(
                negative_count / max(positive_count, 1)
            ),
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    except ImportError:
        print(
            "XGBoost is not installed; "
            "skipping XGBoost experiment."
        )

    comparison = []
    fitted = {}

    # Model training and validation
    for name, estimator in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor()),
                ("classifier", estimator),
            ]
        )

        pipeline.fit(X_fit, y_fit)

        probabilities = pipeline.predict_proba(X_valid)[:, 1]

        pr_auc = average_precision_score(
            y_valid, probabilities
        )

        roc_auc = roc_auc_score(
            y_valid, probabilities
        )

        threshold_info, _ = choose_threshold(
            y_valid.to_numpy(),
            probabilities
        )

        comparison.append(
            {
                "model": name,
                "validation_pr_auc": pr_auc,
                "validation_roc_auc": roc_auc,
                "best_threshold": threshold_info["threshold"],
                "validation_business_cost_inr":
                    threshold_info["total_cost_inr"],
            }
        )

        fitted[name] = pipeline

        print(
            f"{name}: PR-AUC={pr_auc:.4f}, "
            f"ROC-AUC={roc_auc:.4f}, "
            f"threshold={threshold_info['threshold']:.2f}, "
            f"validation_cost=INR "
            f"{threshold_info['total_cost_inr']:.2f}"
        )

    # Compare models
    comparison_df = pd.DataFrame(comparison).sort_values(
        ["validation_pr_auc", "validation_roc_auc"],
        ascending=False
    )

    comparison_df.to_csv(
        REPORT_DIR / "partB_cancellation_model_comparison.csv",
        index=False
    )

    best_name = str(comparison_df.iloc[0]["model"])

    best_threshold = float(
        comparison_df.iloc[0]["best_threshold"]
    )

    print(
        f"\nSelected model by validation PR-AUC: {best_name}"
    )

    print(
        f"Selected validation threshold: {best_threshold:.2f}"
    )

    # Refit selected model on complete training dataset
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("classifier", models[best_name]),
        ]
    )

    final_pipeline.fit(X, y)

    # Final test evaluation
    test_probabilities = (
        final_pipeline.predict_proba(X_test)[:, 1]
    )

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    pr_auc = average_precision_score(
        y_test, test_probabilities
    )

    roc_auc = roc_auc_score(
        y_test, test_probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = fp * FP_COST + fn * FN_COST

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    print("\nFINAL TEST RESULTS")
    print(f"Model: {best_name}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Threshold: {best_threshold:.2f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    print(
        f"Confusion matrix:\n"
        f"{confusion_matrix(y_test, test_predictions, labels=[0, 1])}"
    )

    print(f"Business cost: INR {total_cost:.2f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )

    # Save predictions
    pd.DataFrame(
        {
            "actual_cancelled": y_test.to_numpy(),
            "predicted_probability": test_probabilities,
            "predicted_cancelled": test_predictions,
        }
    ).to_csv(
        REPORT_DIR / "partB_cancellation_test_predictions.csv",
        index=False
    )

    # Save final metrics
    pd.DataFrame(
        [
            {
                "selected_model": best_name,
                "threshold": best_threshold,
                "test_pr_auc": pr_auc,
                "test_roc_auc": roc_auc,
                "test_precision": precision,
                "test_recall": recall,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "false_positive_cost_inr": FP_COST,
                "false_negative_cost_inr": FN_COST,
                "total_business_cost_inr": total_cost,
                "features": json.dumps(FEATURES),
                "excluded_features": json.dumps(
                    [
                        "order_id",
                        "customer_id",
                        "restaurant_id",
                        "prep_time_min",
                        "rider_load",
                        "delivery_time_min",
                        "refund_issued",
                        "is_value_outlier",
                    ]
                ),
            }
        ]
    ).to_csv(
        REPORT_DIR / "partB_cancellation_final_metrics.csv",
        index=False
    )

    # Save model artifact
    artifact = {
        "pipeline": final_pipeline,
        "threshold": best_threshold,
        "model_name": best_name,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "false_positive_cost_inr": FP_COST,
        "false_negative_cost_inr": FN_COST,
        "prediction_stage": "order_placement",
    }

    joblib.dump(
        artifact,
        MODEL_DIR / "cancellation_pipeline.joblib"
    )

    # Reload and validate saved model
    loaded = joblib.load(
        MODEL_DIR / "cancellation_pipeline.joblib"
    )

    sample_predictions = (
        loaded["pipeline"]
        .predict_proba(X_test.head(5))[:, 1]
    )

    if len(sample_predictions) != min(5, len(X_test)):
        raise RuntimeError(
            "Saved pipeline validation failed."
        )

    print("\nSAVED PIPELINE VALIDATION: PASS")

    print(
        "Sample cancellation probabilities:",
        np.round(sample_predictions, 4)
    )

    print("\nPART B CANCELLATION COMPLETED")


if __name__ == "__main__":
    main()
