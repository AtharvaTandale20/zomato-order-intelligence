
import numpy as np
import pandas as pd


def build_features(df, freq_counts):
    x = df.copy()

    # Join restaurant information
    restaurants = pd.read_csv("data/restaurants.csv")
    x = x.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # Time-based features
    x["order_ts"] = pd.to_datetime(x["order_ts"])
    x["hour"] = x["order_ts"].dt.hour
    x["peak_hour"] = x["hour"].between(19, 21).astype(int)

    # Cyclical hour encoding
    x["hour_sin"] = np.sin(2 * np.pi * x["hour"] / 24)
    x["hour_cos"] = np.cos(2 * np.pi * x["hour"] / 24)

    # Restaurant frequency
    x["restaurant_order_frequency"] = (
        x["restaurant_id"].map(freq_counts).fillna(0)
    )

    # Interaction feature
    rain = x["weather"].isin(["rain", "heavy_rain"]).astype(int)
    x["distance_rain_interaction"] = x["distance_km"] * rain

    # Binned feature
    x["distance_band"] = pd.cut(
        x["distance_km"],
        [-np.inf, 3, 8, np.inf],
        labels=["short", "medium", "long"]
    ).astype(str)

    # Remove identifiers and leakage columns
    return x.drop(
        columns=[
            "order_ts",
            "order_id",
            "customer_id",
            "cancelled",
            "refund_issued",
            "delivery_time_min"
        ],
        errors="ignore"
    )
