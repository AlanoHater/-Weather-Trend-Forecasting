"""
Data loading module.
Handles loading raw data from CSV and validating basic structure.
"""

import pandas as pd
from loguru import logger

from src.config import RAW_DATASET_PATH, PROCESSED_DATA_DIR
from src.utils.io import save_dataframe


EXPECTED_COLUMNS = [
    "country", "location_name", "latitude", "longitude", "timezone",
    "last_updated_epoch", "last_updated",
    "temperature_celsius", "temperature_fahrenheit",
    "condition_text",
    "wind_mph", "wind_kph", "wind_degree", "wind_direction",
    "pressure_mb", "pressure_in",
    "precip_mm", "precip_in",
    "humidity", "cloud",
    "feels_like_celsius", "feels_like_fahrenheit",
    "visibility_km", "visibility_miles",
    "uv_index",
    "gust_mph", "gust_kph",
    "air_quality_Carbon_Monoxide", "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5", "air_quality_PM10",
    "air_quality_us-epa-index", "air_quality_gb-defra-index",
    "sunrise", "sunset",
    "moonrise", "moonset",
    "moon_phase", "moon_illumination",
]


def load_raw_data(path: str = None) -> pd.DataFrame:
    path = path or RAW_DATASET_PATH
    logger.info(f"Loading raw data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows x {len(df.columns)} columns")
    _validate_schema(df)
    return df


def _validate_schema(df: pd.DataFrame) -> None:
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    extra = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if missing:
        logger.warning(f"Missing expected columns: {missing}")
    if extra:
        logger.info(f"Found {len(extra)} additional columns: {extra}")
    logger.info(f"Schema validation complete: {len(df.columns)} columns found, "
                f"{len(EXPECTED_COLUMNS)} expected")


def get_data_summary(df: pd.DataFrame) -> dict:
    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.value_counts().to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 ** 2),
        "n_countries": df["country"].nunique() if "country" in df.columns else 0,
        "n_locations": df["location_name"].nunique() if "location_name" in df.columns else 0,
    }
    return summary


def print_data_summary(df: pd.DataFrame) -> None:
    summary = get_data_summary(df)
    logger.info("=" * 60)
    logger.info("DATA SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Shape: {summary['shape'][0]:,} rows x {summary['shape'][1]} columns")
    logger.info(f"Countries: {summary['n_countries']}")
    logger.info(f"Locations: {summary['n_locations']:,}")
    logger.info(f"Memory: {summary['memory_usage_mb']:.1f} MB")
    missing = {k: v for k, v in summary["missing_values"].items() if v > 0}
    if missing:
        logger.warning(f"Missing values: {missing}")
    else:
        logger.info("No missing values detected")
    logger.info("=" * 60)
