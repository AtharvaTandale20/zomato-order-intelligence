
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)

from src.features import build_features


# ==================================================
# 1. SETUP
# ==================================================

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "delivery_time_min"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X = train.drop(columns=[TARGET, "cancelled"])
y = train[TARGET]

Xt = test.drop(columns=[TARGET, "cancelled"])
yt = test[TARGET]


# ==================================================
# 2. TRAIN / VALIDATION SPLIT
# ==================================================

Xtr, Xv, ytr, yv = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)


# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

freq = Xtr["restaurant_id"].value_counts().to_dict()

Ftr = build_features(Xtr, freq)
Fv = build_features(Xv, freq)

numeric = Ftr.select_dtypes(include=np.number).columns.tolist()

categorical = [
    col for col in Ftr.columns
    if col not in numeric
]

preprocessor = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        numeric
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ))
        ]),
        categorical
    )
])

Ztr = preprocessor.fit_transform(Ftr)
Zv = preprocessor.transform(Fv)


# ==================================================
# 4. EXPERIMENT EVALUATION
# ==================================================

experiments = []
fitted_models = {}


def evaluate(name, model, model_type, params):

    model.fit(Ztr, ytr)

    predictions = model.predict(Zv)

    rmse = np.sqrt(
        mean_squared_error(yv, predictions)
    )

    mae = mean_absolute_error(yv, predictions)

    r2 = r2_score(yv, predictions)

    record = {
        "experiment": name,
        "model": model_type,
        "parameters": json.dumps(params, default=str),
        "validation_RMSE": rmse,
        "validation_MAE": mae,
        "validation_R2": r2,
        "oob_score": getattr(model, "oob_score_", np.nan),
        "best_iteration": getattr(model, "best_iteration", np.nan)
    }

    experiments.append(record)

    fitted_models[name] = model

    print(
        f"{name}: "
        f"RMSE={rmse:.3f}, "
        f"MAE={mae:.3f}, "
        f"R2={r2:.4f}"
    )


# ==================================================
# 5. BASELINE MODEL
# ==================================================

baseline = DummyRegressor(strategy="mean")

evaluate(
    "Baseline",
    baseline,
    "DummyRegressor",
    {"strategy": "mean"}
)


# ==================================================
# 6. RIDGE REGRESSION
# ==================================================

ridge_alphas = [
    0.001, 0.01, 0.1, 0.5,
    1, 5, 10, 100
]

for alpha in ridge_alphas:

    model = Ridge(alpha=alpha)

    evaluate(
        f"Ridge_alpha_{alpha}",
        model,
        "Ridge",
        {"alpha": alpha}
    )


# ==================================================
# 7. RANDOM FOREST REGRESSION
# ==================================================

rf_configs = [
    {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 400,
        "max_depth": 20,
        "min_samples_leaf": 3
    }
]

for i, params in enumerate(rf_configs, start=1):

    model = RandomForestRegressor(
        **params,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        bootstrap=True,
        oob_score=True
    )

    evaluate(
        f"RandomForest_{i}",
        model,
        "RandomForest",
        params
    )


# ==================================================
# 8. XGBOOST REGRESSION
# ==================================================

xgb_configs = [
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8
    },
    {
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8
    },
    {
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.9
    }
]

for i, params in enumerate(xgb_configs, start=1):

    model = xgb.XGBRegressor(
        **params,
        n_estimators=1000,
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=50,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )

    model.fit(
        Ztr,
        ytr,
        eval_set=[(Zv, yv)],
        verbose=False
    )

    predictions = model.predict(Zv)

    rmse = np.sqrt(
        mean_squared_error(yv, predictions)
    )

    mae = mean_absolute_error(yv, predictions)

    r2 = r2_score(yv, predictions)

    experiments.append({
        "experiment": f"XGBoost_{i}",
        "model": "XGBoost",
        "parameters": json.dumps(params),
        "validation_RMSE": rmse,
        "validation_MAE": mae,
        "validation_R2": r2,
        "oob_score": np.nan,
        "best_iteration": model.best_iteration
    })

    fitted_models[f"XGBoost_{i}"] = model

    print(
        f"XGBoost_{i}: "
        f"RMSE={rmse:.3f}, "
        f"MAE={mae:.3f}, "
        f"R2={r2:.4f}, "
        f"Best iteration={model.best_iteration}"
    )


# ==================================================
# 9. MODEL COMPARISON
# ==================================================

results = pd.DataFrame(experiments)

results = results.sort_values(
    "validation_RMSE"
).reset_index(drop=True)

results.to_csv(
    "reports/partB_experiment_log.csv",
    index=False
)

best_name = results.iloc[0]["experiment"]

best_model = fitted_models[best_name]

print("\nMODEL COMPARISON")

print(
    results[
        [
            "experiment",
            "validation_RMSE",
            "validation_MAE",
            "validation_R2"
        ]
    ].to_string(index=False)
)

print("\nSelected model:", best_name)


# ==================================================
# 10. FINAL TRAINING
# ==================================================

full_freq = X["restaurant_id"].value_counts().to_dict()

Ffull = build_features(X, full_freq)

Ftest = build_features(Xt, full_freq)

final_preprocessor = clone(preprocessor)

Zfull = final_preprocessor.fit_transform(Ffull)

Ztest = final_preprocessor.transform(Ftest)

final_model = clone(best_model)


# Preserve XGBoost best iteration for final refit.

if isinstance(final_model, xgb.XGBRegressor):

    final_model.set_params(
        n_estimators=best_model.best_iteration + 1,
        early_stopping_rounds=None
    )

final_model.fit(Zfull, y)

pred = final_model.predict(Ztest)


# ==================================================
# 11. FINAL TEST EVALUATION
# ==================================================

baseline_test = DummyRegressor(strategy="mean")

baseline_test.fit(
    np.zeros((len(y), 1)),
    y
)

baseline_pred = baseline_test.predict(
    np.zeros((len(yt), 1))
)

baseline_rmse = np.sqrt(
    mean_squared_error(yt, baseline_pred)
)

test_rmse = np.sqrt(
    mean_squared_error(yt, pred)
)

test_mae = mean_absolute_error(yt, pred)

test_r2 = r2_score(yt, pred)

improvement = (
    (baseline_rmse - test_rmse) / baseline_rmse
) * 100

print("\nFINAL TEST RESULTS")

print(f"Baseline RMSE: {baseline_rmse:.4f}")
print(f"Best model: {best_name}")
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test MAE: {test_mae:.4f}")
print(f"Test R2: {test_r2:.4f}")
print(f"RMSE improvement: {improvement:.2f}%")


# ==================================================
# 12. FEATURE IMPORTANCE
# ==================================================

feature_names = final_preprocessor.get_feature_names_out()

if hasattr(final_model, "feature_importances_"):

    importance = final_model.feature_importances_

elif hasattr(final_model, "coef_"):

    importance = np.abs(
        np.ravel(final_model.coef_)
    )

else:

    importance = np.zeros(len(feature_names))

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
}).sort_values(
    "importance",
    ascending=False
)

feature_importance.to_csv(
    "reports/partB_feature_importance.csv",
    index=False
)


# ==================================================
# 13. RESIDUAL ANALYSIS
# ==================================================

residuals = yt.to_numpy() - pred

residual_data = Ftest.copy()

residual_data["actual"] = yt.to_numpy()

residual_data["predicted"] = pred

residual_data["residual"] = residuals

residual_data["absolute_error"] = np.abs(residuals)

residual_data.to_csv(
    "reports/partB_residuals.csv",
    index=False
)


# ==================================================
# 14. CITY AND DISTANCE ANALYSIS
# ==================================================

group_reports = []

for column in ["city", "distance_band"]:

    grouped = residual_data.groupby(
        column,
        observed=True
    ).agg(
        orders=("actual", "size"),
        MAE=("absolute_error", "mean"),
        RMSE=(
            "residual",
            lambda s: np.sqrt(np.mean(s ** 2))
        ),
        mean_residual=("residual", "mean")
    ).reset_index()

    grouped = grouped.rename(
        columns={column: "segment"}
    )

    grouped["analysis"] = column

    group_reports.append(grouped)

segment_analysis = pd.concat(
    group_reports,
    ignore_index=True
)

segment_analysis.to_csv(
    "reports/partB_segment_analysis.csv",
    index=False
)


# ==================================================
# 15. SAVE COMPLETE PREDICTION PIPELINE
# ==================================================

# IMPORTANT:
# The saved pipeline accepts RAW order data.
# It automatically performs feature engineering,
# preprocessing and prediction.

final_pipeline = Pipeline([
    (
        "features",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": full_freq},
            validate=False
        )
    ),
    (
        "preprocessor",
        final_preprocessor
    ),
    (
        "model",
        final_model
    )
])

joblib.dump(
    final_pipeline,
    "models/eta_pipeline.joblib",
    compress=3
)


# ==================================================
# 16. VERIFY SAVED PIPELINE
# ==================================================

loaded_pipeline = joblib.load(
    "models/eta_pipeline.joblib"
)

sample_predictions = loaded_pipeline.predict(
    Xt.head(5)
)

assert len(sample_predictions) == 5

assert np.isfinite(sample_predictions).all()

print("\nSAVED PIPELINE VALIDATION: PASS")

print("Sample predictions:", sample_predictions)


# ==================================================
# 17. GENERATE FINAL REPORT
# ==================================================

report = f"""# Part B - ETA Modelling

## Dataset
- Training rows: {len(X)}
- Validation rows: {len(Xv)}
- Test rows: {len(Xt)}
- Target: {TARGET}

## Model comparison

{results.to_markdown(index=False)}

## Selected model

{best_name}

## Final test metrics

- Baseline RMSE: {baseline_rmse:.4f}
- Test RMSE: {test_rmse:.4f}
- Test MAE: {test_mae:.4f}
- Test R2: {test_r2:.4f}
- RMSE improvement: {improvement:.2f}%

## Experiment details

- Ridge configurations: 8
- Random Forest configurations: 3
- XGBoost configurations: 3
- Baseline configurations: 1
- Total experiments: {len(results)}

## XGBoost

- Version: {xgb.__version__}
- Early stopping rounds: 50

## Validation protocol

- Fixed 80/20 train-validation split.
- Random state: {RANDOM_STATE}
- Validation data used for model selection.
- Test data used for final evaluation.

## Feature engineering

- Restaurant metadata
- Time-based features
- Cyclical hour encoding
- Restaurant frequency
- Weather-distance interaction
- Distance bands

## Generated outputs

- models/eta_pipeline.joblib
- reports/partB_experiment_log.csv
- reports/partB_feature_importance.csv
- reports/partB_residuals.csv
- reports/partB_segment_analysis.csv

## Leakage register

Excluded:
- order_id
- customer_id
- cancelled
- refund_issued
- delivery_time_min (target)

Operational availability of prep_time_min, rider_load
and is_value_outlier must be confirmed before production use.

## Saved model pipeline

The saved pipeline accepts raw order data and automatically
performs feature engineering, preprocessing and prediction.

Restaurant metadata is loaded from data/restaurants.csv.
"""

Path("reports/partB_eta_model.md").write_text(
    report,
    encoding="utf-8"
)


# ==================================================
# 18. COMPLETION
# ==================================================

print("\n" + "=" * 50)

print("PART B COMPLETED SUCCESSFULLY")

print("=" * 50)

print(f"Total experiments: {len(results)}")

print(f"Selected model: {best_name}")

print(f"Test RMSE: {test_rmse:.4f}")

print(f"Test MAE: {test_mae:.4f}")

print(f"Test R2: {test_r2:.4f}")

print("Saved pipeline validation: PASS")

print("All reports and model artifacts saved.")
