"""
Data cleaning module.
Handles missing values, outliers, normalization, and data validation.
"""

import numpy as np
import pandas as pd
from loguru import logger

from src.config import PHYSICAL_LIMITS, TARGET_COL
from src.utils.helpers import convert_to_utc, add_temporal_features, validate_physical_limits
from src.utils.io import save_dataframe
from src.config import PROCESSED_DATA_DIR
from src.data.validate import full_validation


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Starting data cleaning pipeline")
    initial_rows = len(df)

    df = _remove_duplicates(df)
    df = _fix_data_types(df)
    df = validate_physical_limits(df, PHYSICAL_LIMITS)
    df = full_validation(df)
    df = _handle_missing_values(df)
    df = _standardize_condition_text(df)
    df = convert_to_utc(df)
    df = add_temporal_features(df)
    df = _remove_redundant_columns(df)

    logger.info(f"Cleaning complete: {initial_rows:,} -> {len(df):,} rows "
                f"(removed {initial_rows - len(df):,})")
    return df


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    initial = len(df)
    df = df.drop_duplicates()
    removed = initial - len(df)
    if removed > 0:
        logger.info(f"Removed {removed:,} duplicate rows")
    else:
        logger.info("No duplicate rows found")
    return df


def _fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    float_cols = ["latitude", "longitude", "temperature_celsius", "temperature_fahrenheit",
                  "wind_mph", "wind_kph", "pressure_mb", "pressure_in",
                  "precip_mm", "precip_in", "feels_like_celsius", "feels_like_fahrenheit",
                  "visibility_km", "visibility_miles", "uv_index", "gust_mph", "gust_kph"]
    int_cols = ["humidity", "cloud", "wind_degree", "last_updated_epoch",
                "air_quality_us-epa-index", "air_quality_gb-defra-index", "moon_illumination"]

    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    aq_cols = [c for c in df.columns if c.startswith("air_quality_")
               and c not in ["air_quality_us-epa-index", "air_quality_gb-defra-index"]]
    for col in aq_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    logger.info("Data types fixed")
    return df


def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]

    if len(missing_cols) == 0:
        logger.info("No missing values to handle")
        return df

    logger.info(f"Found missing values in {len(missing_cols)} columns")

    numeric_cols = missing_cols.index[missing_cols.index.isin(df.select_dtypes(include=[np.number]).columns)]
    categorical_cols = missing_cols.index[~missing_cols.index.isin(df.select_dtypes(include=[np.number]).columns)]

    for col in numeric_cols:
        n_missing = missing_cols[col]
        pct = (n_missing / len(df)) * 100
        if pct > 50:
            logger.warning(f"Dropping column '{col}' ({pct:.1f}% missing)")
            df = df.drop(columns=[col])
        elif pct > 5:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"Filled '{col}' with median ({median_val:.2f}), {n_missing} values")
        else:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"Filled '{col}' with median ({median_val:.2f}), {n_missing} values")

    for col in categorical_cols:
        n_missing = missing_cols[col]
        mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else "Unknown"
        df[col] = df[col].fillna(mode_val)
        logger.info(f"Filled '{col}' with mode ('{mode_val}'), {n_missing} values")

    return df


def _standardize_condition_text(df: pd.DataFrame) -> pd.DataFrame:
    if "condition_text" not in df.columns:
        return df

    df = df.copy()
    df["condition_text"] = df["condition_text"].str.strip().str.title()
    n_unique_before = df["condition_text"].nunique()

    replacements = {
        "Partly Cloudy": "Partly Cloudy",
        "Partly cloudy": "Partly Cloudy",
        "Light Rain": "Light Rain",
        "Light rain": "Light Rain",
        "Heavy Rain": "Heavy Rain",
        "Heavy rain": "Heavy Rain",
    }
    df["condition_text"] = df["condition_text"].replace(replacements)

    n_unique_after = df["condition_text"].nunique()
    logger.info(f"Standardized condition_text: {n_unique_before} -> {n_unique_after} unique values")
    return df


def _remove_redundant_columns(df: pd.DataFrame) -> pd.DataFrame:
    redundant_pairs = [
        ("temperature_fahrenheit", "temperature_celsius"),
        ("feels_like_fahrenheit", "feels_like_celsius"),
        ("wind_mph", "wind_kph"),
        ("gust_mph", "gust_kph"),
        ("pressure_in", "pressure_mb"),
        ("precip_in", "precip_mm"),
        ("visibility_miles", "visibility_km"),
    ]

    df = df.copy()
    removed = []
    for imperial, metric in redundant_pairs:
        if imperial in df.columns and metric in df.columns:
            df = df.drop(columns=[imperial])
            removed.append(imperial)

    if removed:
        logger.info(f"Removed {len(removed)} redundant imperial columns: {removed}")
    return df


def save_cleaned_data(df: pd.DataFrame, filename: str = "cleaned_weather.parquet") -> None:
    output_path = PROCESSED_DATA_DIR / filename
    save_dataframe(df, output_path)
    logger.info(f"Cleaned data saved to {output_path}")
