"""
Data validation module.
Validates data quality and generates comprehensive reports.
"""

import pandas as pd
import numpy as np
from loguru import logger


AIR_QUALITY_LIMITS = {
    "air_quality_Carbon_Monoxide": (0, 50000),
    "air_quality_Ozone": (0, 500),
    "air_quality_Nitrogen_dioxide": (0, 500),
    "air_quality_Sulphur_dioxide": (0, 500),
    "air_quality_PM2.5": (0, 1000),
    "air_quality_PM10": (0, 2000),
    "air_quality_us-epa-index": (1, 6),
    "air_quality_gb-defra-index": (1, 10),
}

SENTINEL_VALUES = [-9999, -999, -99, -9999.0]


def detect_sentinel_values(df: pd.DataFrame) -> dict:
    results = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        for sentinel in SENTINEL_VALUES:
            count = (df[col] == sentinel).sum()
            if count > 0:
                key = f"{col}=={sentinel}"
                results[key] = count
                logger.warning(f"Sentinel value detected: {col} == {sentinel} ({count} rows)")
    return results


def replace_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    total_replaced = 0

    for col in numeric_cols:
        for sentinel in SENTINEL_VALUES:
            mask = df[col] == sentinel
            count = mask.sum()
            if count > 0:
                median_val = df.loc[~mask, col].median()
                df.loc[mask, col] = median_val
                total_replaced += count
                logger.info(f"Replaced {count} sentinel values ({sentinel}) in '{col}' with median ({median_val:.2f})")

    logger.info(f"Total sentinel values replaced: {total_replaced}")
    return df


def validate_air_quality(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    removed_total = 0

    for col, (min_val, max_val) in AIR_QUALITY_LIMITS.items():
        if col not in df.columns:
            continue
        mask = (df[col] >= min_val) & (df[col] <= max_val)
        removed = (~mask).sum()
        if removed > 0:
            logger.warning(f"Removed {removed} rows from '{col}' outside [{min_val}, {max_val}]")
            median_val = df.loc[mask, col].median()
            df.loc[~mask, col] = median_val
            removed_total += removed

    logger.info(f"Air quality validation complete: {removed_total} values corrected")
    return df


def remove_location_time_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    initial = len(df)
    time_col = "datetime_utc" if "datetime_utc" in df.columns else "last_updated_epoch"
    df = df.drop_duplicates(subset=["location_name", time_col], keep="first")
    removed = initial - len(df)
    if removed > 0:
        logger.info(f"Removed {removed} duplicate (location, {time_col}) pairs")
    return df


def full_validation(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Starting full data validation")

    df = remove_location_time_duplicates(df)
    df = replace_sentinels(df)
    df = validate_air_quality(df)

    logger.info(f"Validation complete. Final shape: {df.shape}")
    return df


def generate_quality_report(df: pd.DataFrame) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("DATA QUALITY REPORT")
    lines.append("=" * 60)
    lines.append(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} cols")
    lines.append(f"Memory: {df.memory_usage(deep=True).sum() / (1024**2):.1f} MB")

    missing = df.isnull().sum().sum()
    lines.append(f"Missing values: {missing}")

    lines.append(f"\nDate range: {df['datetime_utc'].min()} to {df['datetime_utc'].max()}")
    lines.append(f"Countries: {df['country'].nunique()}")
    lines.append(f"Locations: {df['location_name'].nunique()}")

    lines.append("\n--- Numeric Summary ---")
    for col in df.select_dtypes(include=[np.number]).columns:
        lines.append(f"  {col:40s} | [{df[col].min():>10.2f}, {df[col].max():>10.2f}] | mean={df[col].mean():>10.2f}")

    return "\n".join(lines)
