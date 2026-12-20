from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "delivery_time_min",
    "cancelled",
}

ALLOWED_CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
}

IMPUTED_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def validate_orders(df: pd.DataFrame, dataset_name: str,
                    require_imputed: bool = False) -> list:
    """Return a list of data-quality issues for an orders dataset."""

    issues = []

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        return [f"Missing columns: {sorted(missing_columns)}"]

    if df["order_id"].duplicated().any():
        issues.append("Duplicate order_id values found")

    invalid_cities = set(df["city"].dropna().unique()) - ALLOWED_CITIES

    if invalid_cities:
        issues.append(f"Unexpected city values: {sorted(invalid_cities)}")

    items = pd.to_numeric(df["items"], errors="coerce")

    if items.isna().any() or (items < 1).any():
        issues.append("Items contains missing or impossible values")

    distance = pd.to_numeric(df["distance_km"], errors="coerce")

    if (distance.dropna() <= 0).any():
        issues.append("Non-positive distance values found")

    order_value = pd.to_numeric(df["order_value_inr"], errors="coerce")

    if order_value.isna().any():
        issues.append("Order value contains non-numeric or missing values")

    timestamps = pd.to_datetime(df["order_ts"], errors="coerce")

    if timestamps.isna().any():
        issues.append("Invalid or missing order timestamps found")
    else:
        start = pd.Timestamp("2026-01-01 00:00")
        end = pd.Timestamp("2026-04-30 23:59")

        if not timestamps.between(start, end).all():
            issues.append("Timestamps outside the expected date range")

    if df["cancelled"].isna().any():
        issues.append("Cancelled target contains missing values")
    elif not set(df["cancelled"].unique()).issubset({0, 1}):
        issues.append("Cancelled target must contain only 0 and 1")

    if require_imputed:
        missing_counts = df[IMPUTED_COLUMNS].isna().sum()
        missing_counts = missing_counts[missing_counts > 0]

        if not missing_counts.empty:
            issues.append(
                f"Imputation incomplete: {missing_counts.to_dict()}"
            )

    return issues