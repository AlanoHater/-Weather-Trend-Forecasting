"""
Feature engineering module.
Creates lag features, rolling statistics, and derived variables.
"""

import numpy as np
import pandas as pd
from loguru import logger


def create_lag_features(df: pd.DataFrame,
                       target_col: str = "temperature_celsius",
                       group_col: str = "location_name",
                       lags: list = None) -> pd.DataFrame:
    if lags is None:
        lags = [1, 2, 3, 7, 14, 30]

    df = df.copy()
    df = df.sort_values([group_col, "datetime_utc"])

    for lag in lags:
        col_name = f"{target_col}_lag_{lag}"
        df[col_name] = df.groupby(group_col)[target_col].shift(lag)

    logger.info(f"Created {len(lags)} lag features for '{target_col}'")
    return df


def create_rolling_features(df: pd.DataFrame,
                            target_col: str = "temperature_celsius",
                            group_col: str = "location_name",
                            windows: list = None) -> pd.DataFrame:
    if windows is None:
        windows = [3, 7, 14, 30]

    df = df.copy()
    df = df.sort_values([group_col, "datetime_utc"])

    for window in windows:
        grouped = df.groupby(group_col)[target_col]

        shifted = grouped.shift(1)

        df[f"{target_col}_rolling_mean_{window}"] = grouped.transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )
        df[f"{target_col}_rolling_std_{window}"] = grouped.transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).std()
        )
        df[f"{target_col}_rolling_min_{window}"] = grouped.transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).min()
        )
        df[f"{target_col}_rolling_max_{window}"] = grouped.transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).max()
        )

    n_features = len(windows) * 4
    logger.info(f"Created {n_features} rolling features for '{target_col}'")
    return df


def create_difference_features(df: pd.DataFrame,
                               target_col: str = "temperature_celsius",
                               group_col: str = "location_name") -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, "datetime_utc"])

    df[f"{target_col}_diff_1"] = df.groupby(group_col)[target_col].diff(1)
    df[f"{target_col}_diff_7"] = df.groupby(group_col)[target_col].diff(7)

    logger.info(f"Created difference features for '{target_col}'")
    return df


def create_aggregate_daily(df: pd.DataFrame,
                           group_col: str = "location_name",
                           target_cols: list = None) -> pd.DataFrame:
    if target_cols is None:
        target_cols = ["temperature_celsius", "humidity", "pressure_mb",
                       "wind_kph", "precip_mm", "cloud", "uv_index"]

    available_cols = [c for c in target_cols if c in df.columns]

    df = df.copy()
    df["date"] = pd.to_datetime(df["datetime_utc"]).dt.date

    agg_dict = {}
    for col in available_cols:
        agg_dict[col] = ["mean", "min", "max", "std"]

    agg_dict["humidity"] = ["mean", "min", "max"]
    agg_dict["cloud"] = ["mean"]

    daily = df.groupby([group_col, "date"]).agg(agg_dict)
    daily.columns = [f"{col}_{stat}" for col, stat in daily.columns]
    daily = daily.reset_index()

    geo_cols = [group_col, "country", "latitude", "longitude", "timezone"]
    available_geo = [c for c in geo_cols if c in df.columns]
    geo_info = df[available_geo].drop_duplicates(subset=[group_col])
    daily = daily.merge(geo_info, on=group_col, how="left")

    logger.info(f"Created daily aggregates: {len(daily):,} rows from {len(df):,} observations")
    return daily


def create_climate_zone(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def classify_zone(lat):
        abs_lat = abs(lat)
        if abs_lat <= 23.5:
            return "Tropical"
        elif abs_lat <= 35:
            return "Subtropical"
        elif abs_lat <= 60:
            return "Temperate"
        elif abs_lat <= 66.5:
            return "Subarctic"
        else:
            return "Polar"

    if "latitude" in df.columns:
        df["climate_zone"] = df["latitude"].apply(classify_zone)
        logger.info(f"Climate zones assigned: {df['climate_zone'].value_counts().to_dict()}")
    return df


def create_air_quality_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "air_quality_PM2.5" in df.columns and "air_quality_PM10" in df.columns:
        df["aqi_composite"] = (
            df["air_quality_PM2.5"].fillna(0) * 0.5 +
            df["air_quality_PM10"].fillna(0) * 0.3 +
            df["air_quality_Ozone"].fillna(0) * 0.1 +
            df["air_quality_Nitrogen_dioxide"].fillna(0) * 0.1
        )
        logger.info("Created composite air quality index")

    return df


def engineer_all_features(df: pd.DataFrame,
                          target_col: str = "temperature_celsius",
                          group_col: str = "location_name") -> pd.DataFrame:
    logger.info("Starting full feature engineering pipeline")

    df = create_climate_zone(df)
    df = create_air_quality_index(df)
    df = create_lag_features(df, target_col, group_col)
    df = create_rolling_features(df, target_col, group_col)
    df = create_difference_features(df, target_col, group_col)

    logger.info(f"Feature engineering complete. Final shape: {df.shape}")
    return df
