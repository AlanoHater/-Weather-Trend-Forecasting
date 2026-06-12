"""
Time series preparation module.
Creates daily aggregated time series for forecasting.
"""

import pandas as pd
import numpy as np
from loguru import logger

from src.config import PROCESSED_DATA_DIR, TARGET_COL
from src.utils.io import load_dataframe


def prepare_daily_series(df: pd.DataFrame = None,
                         location: str = None,
                         target_col: str = TARGET_COL) -> pd.DataFrame:
    if df is None:
        df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")

    df = df.copy()
    df["date"] = pd.to_datetime(df["datetime_utc"]).dt.date

    if location:
        df = df[df["location_name"] == location]
        logger.info(f"Filtered to location: {location}")

    daily = df.groupby("date").agg({
        target_col: "mean",
        "humidity": "mean",
        "pressure_mb": "mean",
        "wind_kph": "mean",
        "precip_mm": "sum",
        "cloud": "mean",
        "uv_index": "mean",
    }).reset_index()

    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)

    logger.info(f"Created daily series: {len(daily)} days, "
                f"{daily['date'].min().date()} to {daily['date'].max().date()}")

    return daily


def prepare_multi_location_series(df: pd.DataFrame = None,
                                  min_days: int = 30) -> dict:
    if df is None:
        df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")

    df = df.copy()
    df["date"] = pd.to_datetime(df["datetime_utc"]).dt.date

    locations = df["location_name"].unique()
    series_dict = {}

    for loc in locations:
        loc_df = df[df["location_name"] == loc]
        daily = loc_df.groupby("date").agg({
            TARGET_COL: "mean",
            "humidity": "mean",
            "pressure_mb": "mean",
            "wind_kph": "mean",
            "precip_mm": "sum",
        }).reset_index()

        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.sort_values("date").reset_index(drop=True)

        if len(daily) >= min_days:
            series_dict[loc] = daily

    logger.info(f"Prepared {len(series_dict)} location series (min {min_days} days each)")
    return series_dict


def create_train_test_split(daily_df: pd.DataFrame,
                            test_days: int = 30) -> tuple:
    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    split_idx = len(daily_df) - test_days

    train = daily_df.iloc[:split_idx].copy()
    test = daily_df.iloc[split_idx:].copy()

    logger.info(f"Train: {len(train)} days, Test: {len(test)} days")
    return train, test


def create_forecasting_features(daily_df: pd.DataFrame,
                                target_col: str = TARGET_COL) -> pd.DataFrame:
    df = daily_df.copy()

    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["dayofyear"] = df["date"].dt.dayofyear
    df["quarter"] = df["date"].dt.quarter
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    import math
    df["month_sin"] = df["month"].apply(lambda m: math.sin(2 * math.pi * m / 12))
    df["month_cos"] = df["month"].apply(lambda m: math.cos(2 * math.pi * m / 12))
    df["dayofyear_sin"] = df["dayofyear"].apply(lambda d: math.sin(2 * math.pi * d / 365))
    df["dayofyear_cos"] = df["dayofyear"].apply(lambda d: math.cos(2 * math.pi * d / 365))

    for lag in [1, 2, 3, 7, 14, 30]:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

    for window in [3, 7, 14, 30]:
        df[f"{target_col}_rolling_mean_{window}"] = df[target_col].shift(1).rolling(window=window, min_periods=1).mean()
        df[f"{target_col}_rolling_std_{window}"] = df[target_col].shift(1).rolling(window=window, min_periods=1).std()

    df[f"{target_col}_diff_1"] = df[target_col].diff(1)
    df[f"{target_col}_diff_7"] = df[target_col].diff(7)

    df = df.dropna().reset_index(drop=True)
    logger.info(f"Created {len(df.columns) - 2} forecasting features")

    return df


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()

    daily = prepare_daily_series()
    print(f"\nDaily series shape: {daily.shape}")
    print(daily.head())
    print(daily.describe())
