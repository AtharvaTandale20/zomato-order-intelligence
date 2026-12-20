# Part B - ETA Modelling

## Dataset
- Training rows: 9568
- Validation rows: 1914
- Test rows: 2392
- Target: delivery_time_min

## Model comparison

| experiment        | model          | parameters                                                      |   validation_RMSE |   validation_MAE |   validation_R2 |   oob_score |   best_iteration |
|:------------------|:---------------|:----------------------------------------------------------------|------------------:|-----------------:|----------------:|------------:|-----------------:|
| Ridge_alpha_10    | Ridge          | {"alpha": 10}                                                   |           4.77827 |          3.4748  |     0.888472    |  nan        |              nan |
| Ridge_alpha_5     | Ridge          | {"alpha": 5}                                                    |           4.77935 |          3.47473 |     0.888421    |  nan        |              nan |
| Ridge_alpha_1     | Ridge          | {"alpha": 1}                                                    |           4.78078 |          3.47516 |     0.888354    |  nan        |              nan |
| Ridge_alpha_0.5   | Ridge          | {"alpha": 0.5}                                                  |           4.781   |          3.47524 |     0.888344    |  nan        |              nan |
| Ridge_alpha_0.1   | Ridge          | {"alpha": 0.1}                                                  |           4.78118 |          3.47531 |     0.888336    |  nan        |              nan |
| Ridge_alpha_0.01  | Ridge          | {"alpha": 0.01}                                                 |           4.78122 |          3.47533 |     0.888334    |  nan        |              nan |
| Ridge_alpha_0.001 | Ridge          | {"alpha": 0.001}                                                |           4.78122 |          3.47533 |     0.888334    |  nan        |              nan |
| Ridge_alpha_100   | Ridge          | {"alpha": 100}                                                  |           4.82492 |          3.52461 |     0.886283    |  nan        |              nan |
| XGBoost_1         | XGBoost        | {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8}       |           4.87828 |          3.56519 |     0.883754    |  nan        |              228 |
| XGBoost_2         | XGBoost        | {"max_depth": 5, "learning_rate": 0.05, "subsample": 0.8}       |           4.91387 |          3.60421 |     0.882052    |  nan        |              146 |
| XGBoost_3         | XGBoost        | {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.9}       |           4.92989 |          3.59975 |     0.881281    |  nan        |              327 |
| RandomForest_2    | RandomForest   | {"n_estimators": 300, "max_depth": null, "min_samples_leaf": 2} |           5.21987 |          3.87021 |     0.866904    |    0.866991 |              nan |
| RandomForest_1    | RandomForest   | {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 2}   |           5.23232 |          3.88125 |     0.866269    |    0.86655  |              nan |
| RandomForest_3    | RandomForest   | {"n_estimators": 400, "max_depth": 20, "min_samples_leaf": 3}   |           5.23842 |          3.88411 |     0.865956    |    0.867269 |              nan |
| Baseline          | DummyRegressor | {"strategy": "mean"}                                            |          14.3093  |         11.2874  |    -0.000187921 |  nan        |              nan |

## Selected model

Ridge_alpha_10

## Final test metrics

- Baseline RMSE: 14.7496
- Test RMSE: 4.9221
- Test MAE: 3.5371
- Test R2: 0.8886
- RMSE improvement: 66.63%

## Experiment details

- Ridge configurations: 8
- Random Forest configurations: 3
- XGBoost configurations: 3
- Baseline configurations: 1
- Total experiments: 15

## XGBoost

- Version: 3.4.1
- Early stopping rounds: 50

## Validation protocol

- Fixed 80/20 train-validation split.
- Random state: 42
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
