"""
General helper utilities for date handling, timezone conversion, etc.
"""

import math

import pandas as pd
from loguru import logger


def convert_to_utc(df: pd.DataFrame,
                   local_col: str = "last_updated",
                   tz_col: str = "timezone",
                   epoch_col: str = "last_updated_epoch") -> pd.DataFrame:
    df = df.copy()
    if epoch_col in df.columns:
        df["datetime_utc"] = pd.to_datetime(df[epoch_col], unit="s", utc=True)
        logger.info("Converted to UTC using last_updated_epoch")
    else:
        df["datetime_local"] = pd.to_datetime(df[local_col], format="%Y-%m-%d %H:%M")
        df["datetime_utc"] = df.apply(
            lambda row: row["datetime_local"].tz_localize(row[tz_col]).tz_convert("UTC"),
            axis=1,
        )
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
        logger.info("Converted to UTC using timezone column")
    return df


def add_temporal_features(df: pd.DataFrame,
                          datetime_col: str = "datetime_utc") -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[datetime_col])
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["dayofweek"] = dt.dt.dayofweek
    df["dayofyear"] = dt.dt.dayofyear
    df["hour"] = dt.dt.hour
    df["week"] = dt.dt.isocalendar().week.astype(int)
    df["quarter"] = dt.dt.quarter
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    df["month_sin"] = df["month"].apply(lambda m: math.sin(2 * math.pi * m / 12))
    df["month_cos"] = df["month"].apply(lambda m: math.cos(2 * math.pi * m / 12))
    df["day_sin"] = df["day"].apply(lambda d: math.sin(2 * math.pi * d / 31))
    df["day_cos"] = df["day"].apply(lambda d: math.cos(2 * math.pi * d / 31))
    df["hour_sin"] = df["hour"].apply(lambda h: math.sin(2 * math.pi * h / 24))
    df["hour_cos"] = df["hour"].apply(lambda h: math.cos(2 * math.pi * h / 24))

    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Fall"

    df["season"] = df["month"].apply(get_season)
    logger.info(f"Added {15} temporal features")
    return df


def validate_physical_limits(df: pd.DataFrame, limits: dict) -> pd.DataFrame:
    df = df.copy()
    removed_total = 0
    for col, (min_val, max_val) in limits.items():
        if col not in df.columns:
            continue
        mask = (df[col] >= min_val) & (df[col] <= max_val)
        removed = (~mask).sum()
        if removed > 0:
            logger.warning(f"Removed {removed} rows from '{col}' outside [{min_val}, {max_val}]")
            df = df[mask]
            removed_total += removed
    if removed_total == 0:
        logger.info("All values within physical limits")
    else:
        logger.info(f"Total rows removed for physical violations: {removed_total}")
    return df
