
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
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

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


# ============================================================
# FEATURE CONFIGURATION
# ============================================================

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


EXCLUDED_FEATURES = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "refund_issued",
    "is_value_outlier",
]


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:

    frame = frame.copy()

    timestamp = pd.to_datetime(
        frame["order_ts"],
        errors="coerce"
    )

    frame["order_hour"] = timestamp.dt.hour

    frame["order_day_of_week"] = (
        timestamp.dt.day_of_week
    )

    frame["order_month"] = timestamp.dt.month

    frame["is_weekend"] = (
        timestamp.dt.day_of_week
        .isin([5, 6])
        .astype(float)
    )

    return frame


# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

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
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )

    categorical = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical,
                CATEGORICAL_FEATURES
            ),
        ],
        remainder="drop",
    )


# ============================================================
# BUSINESS COST CALCULATION
# ============================================================

def business_cost(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        fp * FP_COST
        +
        fn * FN_COST
    )

    return (
        float(cost),
        int(tn),
        int(fp),
        int(fn),
        int(tp)
    )


# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================

def choose_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray
):

    thresholds = np.unique(
        np.r_[
            np.arange(0.02, 0.81, 0.01),
            0.5
        ]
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

    return (
        results.iloc[0].to_dict(),
        results
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

def calculate_classification_metrics(
    y_true: np.ndarray,
    predictions: np.ndarray,
    tn: int,
    fp: int,
):

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    f2 = fbeta_score(
        y_true,
        predictions,
        beta=2,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_true,
        predictions
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    mcc = matthews_corrcoef(
        y_true,
        predictions
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "balanced_accuracy": float(balanced_acc),
        "specificity": float(specificity),
        "mcc": float(mcc),
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("PART B - CANCELLATION PREDICTION")
    print("=" * 60)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():

        raise FileNotFoundError(
            "Expected data/train.csv and data/test.csv"
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    print("\nDataset loaded successfully.")

    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    # --------------------------------------------------------
    # FEATURE ENGINEERING
    # --------------------------------------------------------

    train = add_time_features(train)
    test = add_time_features(test)

    # --------------------------------------------------------
    # COLUMN VALIDATION
    # --------------------------------------------------------

    required = set(
        FEATURES + ["order_ts", TARGET]
    )

    missing_train = required - set(train.columns)
    missing_test = required - set(test.columns)

    if missing_train:

        raise ValueError(
            f"Training data is missing columns: "
            f"{sorted(missing_train)}"
        )

    if missing_test:

        raise ValueError(
            f"Test data is missing columns: "
            f"{sorted(missing_test)}"
        )

    if train["order_ts"].isna().all():

        raise ValueError(
            "All training timestamps are invalid."
        )

    if test["order_ts"].isna().all():

        raise ValueError(
            "All test timestamps are invalid."
        )

    if train.empty or test.empty:

        raise ValueError(
            "Training or testing dataset is empty."
        )

    # --------------------------------------------------------
    # TARGET VALIDATION
    # --------------------------------------------------------

    if train[TARGET].isna().any() or test[TARGET].isna().any():

        raise ValueError(
            "Target column contains missing values."
        )

    if not set(train[TARGET].unique()).issubset({0, 1}):

        raise ValueError(
            "Training target must contain binary values 0 and 1."
        )

    if not set(test[TARGET].unique()).issubset({0, 1}):

        raise ValueError(
            "Test target must contain binary values 0 and 1."
        )

    if train[TARGET].nunique() != 2:

        raise ValueError(
            "Training target must contain both classes."
        )

    if test[TARGET].nunique() != 2:

        raise ValueError(
            "Test target must contain both classes."
        )

    # --------------------------------------------------------
    # PREPARE FEATURES AND TARGET
    # --------------------------------------------------------

    X = train[FEATURES]

    y = train[TARGET].astype(int)

    X_test = test[FEATURES]

    y_test = test[TARGET].astype(int)

    # --------------------------------------------------------
    # TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------

    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nTraining and validation split completed.")

    print("Training samples:", len(X_fit))
    print("Validation samples:", len(X_valid))

    # --------------------------------------------------------
    # CANDIDATE MODELS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # OPTIONAL XGBOOST
    # --------------------------------------------------------

    try:

        from xgboost import XGBClassifier

        negative_count = int(
            (y_fit == 0).sum()
        )

        positive_count = int(
            (y_fit == 1).sum()
        )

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
                negative_count /
                max(positive_count, 1)
            ),

            n_jobs=-1,

            random_state=RANDOM_STATE,

        )

    except ImportError:

        print(
            "\nXGBoost is not installed; "
            "skipping XGBoost experiment."
        )

    # --------------------------------------------------------
    # MODEL TRAINING AND VALIDATION
    # --------------------------------------------------------

    comparison = []

    for name, estimator in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    make_preprocessor()
                ),
                (
                    "classifier",
                    estimator
                ),
            ]
        )

        pipeline.fit(
            X_fit,
            y_fit
        )

        probabilities = (
            pipeline.predict_proba(X_valid)[:, 1]
        )

        if not np.isfinite(probabilities).all():

            raise RuntimeError(
                f"{name} generated invalid validation probabilities."
            )

        pr_auc = average_precision_score(
            y_valid,
            probabilities
        )

        roc_auc = roc_auc_score(
            y_valid,
            probabilities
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

                "best_threshold": (
                    threshold_info["threshold"]
                ),

                "validation_business_cost_inr": (
                    threshold_info["total_cost_inr"]
                ),
            }
        )

        print(
            f"{name}: "
            f"PR-AUC={pr_auc:.4f}, "
            f"ROC-AUC={roc_auc:.4f}, "
            f"threshold={threshold_info['threshold']:.2f}, "
            f"validation_cost=INR "
            f"{threshold_info['total_cost_inr']:.2f}"
        )

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    comparison_df = pd.DataFrame(
        comparison
    ).sort_values(
        ["validation_pr_auc", "validation_roc_auc"],
        ascending=False
    )

    comparison_path = (
        REPORT_DIR /
        "partB_cancellation_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    best_name = str(
        comparison_df.iloc[0]["model"]
    )

    best_threshold = float(
        comparison_df.iloc[0]["best_threshold"]
    )

    print("\n" + "=" * 60)

    print("MODEL SELECTION")

    print("=" * 60)

    print(
        f"Selected model: {best_name}"
    )

    print(
        f"Selected validation threshold: {best_threshold:.2f}"
    )

    # --------------------------------------------------------
    # REFIT SELECTED MODEL
    # --------------------------------------------------------

    print("\nRefitting selected model on complete training data...")

    final_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                make_preprocessor()
            ),
            (
                "classifier",
                models[best_name]
            ),
        ]
    )

    final_pipeline.fit(
        X,
        y
    )

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------

    test_probabilities = (
        final_pipeline.predict_proba(X_test)[:, 1]
    )

    if not np.isfinite(test_probabilities).all():

        raise RuntimeError(
            "Final model produced non-finite probabilities."
        )

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    pr_auc = average_precision_score(
        y_test,
        test_probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fp * FP_COST +
        fn * FN_COST
    )

    metrics = calculate_classification_metrics(
        y_test.to_numpy(),
        test_predictions,
        int(tn),
        int(fp)
    )

    # --------------------------------------------------------
    # PRINT FINAL RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("FINAL TEST RESULTS")

    print("=" * 60)

    print(f"Model: {best_name}")

    print(f"PR-AUC: {pr_auc:.4f}")

    print(f"ROC-AUC: {roc_auc:.4f}")

    print(f"Threshold: {best_threshold:.2f}")

    print(f"Precision: {metrics['precision']:.4f}")

    print(f"Recall: {metrics['recall']:.4f}")

    print(f"F1-score: {metrics['f1']:.4f}")

    print(f"F2-score: {metrics['f2']:.4f}")

    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Specificity: "
        f"{metrics['specificity']:.4f}"
    )

    print(f"MCC: {metrics['mcc']:.4f}")

    print("\nConfusion matrix:")

    print(
        confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1]
        )
    )

    print(f"\nTrue Negatives: {tn}")

    print(f"False Positives: {fp}")

    print(f"False Negatives: {fn}")

    print(f"True Positives: {tp}")

    print(f"\nBusiness cost: INR {total_cost:.2f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame(
        {
            "actual_cancelled": y_test.to_numpy(),

            "predicted_probability": test_probabilities,

            "predicted_cancelled": test_predictions,
        }
    )

    predictions_df.to_csv(
        REPORT_DIR /
        "partB_cancellation_test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # SAVE FINAL METRICS
    # --------------------------------------------------------

    final_metrics = {

        "selected_model": best_name,

        "threshold": best_threshold,

        "test_pr_auc": pr_auc,

        "test_roc_auc": roc_auc,

        "test_precision": metrics["precision"],

        "test_recall": metrics["recall"],

        "test_f1": metrics["f1"],

        "test_f2": metrics["f2"],

        "test_balanced_accuracy": (
            metrics["balanced_accuracy"]
        ),

        "test_specificity": metrics["specificity"],

        "test_mcc": metrics["mcc"],

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "tp": int(tp),

        "false_positive_cost_inr": FP_COST,

        "false_negative_cost_inr": FN_COST,

        "total_business_cost_inr": total_cost,

        "features": json.dumps(FEATURES),

        "excluded_features": json.dumps(
            EXCLUDED_FEATURES
        ),

    }

    pd.DataFrame(
        [final_metrics]
    ).to_csv(
        REPORT_DIR /
        "partB_cancellation_final_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # SAVE MODEL ARTIFACT
    # --------------------------------------------------------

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

    model_path = (
        MODEL_DIR /
        "cancellation_pipeline.joblib"
    )

    joblib.dump(
        artifact,
        model_path
    )

    print(
        f"\nModel saved: {model_path}"
    )

    # --------------------------------------------------------
    # RELOAD AND VALIDATE SAVED MODEL
    # --------------------------------------------------------

    loaded = joblib.load(
        model_path
    )

    required_artifact_keys = {
        "pipeline",
        "threshold",
        "model_name",
        "features",
        "numeric_features",
        "categorical_features",
        "false_positive_cost_inr",
        "false_negative_cost_inr",
        "prediction_stage",
    }

    if not required_artifact_keys.issubset(loaded.keys()):

        raise RuntimeError(
            "Saved model artifact is missing required fields."
        )

    if loaded["model_name"] != best_name:

        raise RuntimeError(
            "Saved model name validation failed."
        )

    if loaded["features"] != FEATURES:

        raise RuntimeError(
            "Saved model feature validation failed."
        )

    if not np.isclose(
        loaded["threshold"],
        best_threshold
    ):

        raise RuntimeError(
            "Saved model threshold validation failed."
        )

    sample_predictions = (
        loaded["pipeline"]
        .predict_proba(X_test.head(5))[:, 1]
    )

    if len(sample_predictions) != min(5, len(X_test)):

        raise RuntimeError(
            "Saved pipeline validation failed: "
            "incorrect prediction count."
        )

    if not np.isfinite(sample_predictions).all():

        raise RuntimeError(
            "Saved pipeline produced non-finite probabilities."
        )

    if not (
        (sample_predictions >= 0).all()
        and
        (sample_predictions <= 1).all()
    ):

        raise RuntimeError(
            "Saved pipeline produced invalid probabilities."
        )

    print("\nSAVED PIPELINE VALIDATION: PASS")

    print(
        "Sample cancellation probabilities:",
        np.round(sample_predictions, 4)
    )

    print("\nREPORTS GENERATED:")

    print(
        "- partB_cancellation_model_comparison.csv"
    )

    print(
        "- partB_cancellation_final_metrics.csv"
    )

    print(
        "- partB_cancellation_test_predictions.csv"
    )

    print("\nPART B CANCELLATION COMPLETED")

    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
