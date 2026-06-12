"""Data quality analysis script."""

import pandas as pd
import numpy as np
from src.utils.io import load_dataframe
from src.config import PROCESSED_DATA_DIR


def main():
    df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")

    print("=" * 60)
    print("DATA QUALITY REPORT - CLEANED DATA")
    print("=" * 60)

    print(f"\nShape: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"Memory: {df.memory_usage(deep=True).sum() / (1024**2):.1f} MB")

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) == 0:
        print("No missing values")
    else:
        print(missing_cols)

    print("\n--- Numeric Column Stats ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        stats = df[col].describe()
        min_val = stats["min"]
        mean_val = stats["mean"]
        max_val = stats["max"]
        std_val = stats["std"]
        print(f"{col:40s} | min={min_val:>12.2f} | mean={mean_val:>12.2f} | max={max_val:>12.2f} | std={std_val:>10.2f}")

    print("\n--- Date Range ---")
    print(f"First: {df['datetime_utc'].min()}")
    print(f"Last:  {df['datetime_utc'].max()}")
    print(f"Days span: {(df['datetime_utc'].max() - df['datetime_utc'].min()).days}")

    print("\n--- Geographic Coverage ---")
    print(f"Countries: {df['country'].nunique()}")
    print(f"Locations: {df['location_name'].nunique()}")
    print(f"Lat range: [{df['latitude'].min():.2f}, {df['latitude'].max():.2f}]")
    print(f"Lon range: [{df['longitude'].min():.2f}, {df['longitude'].max():.2f}]")

    print("\n--- Condition Text (top 15) ---")
    print(df["condition_text"].value_counts().head(15).to_string())

    print("\n--- Season Distribution ---")
    print(df["season"].value_counts().to_string())

    print("\n--- Climate Zone Distribution ---")
    abs_lat = df["latitude"].abs()
    zones = {
        "Tropical (0-23.5)": ((abs_lat >= 0) & (abs_lat <= 23.5)).sum(),
        "Subtropical (23.5-35)": ((abs_lat > 23.5) & (abs_lat <= 35)).sum(),
        "Temperate (35-60)": ((abs_lat > 35) & (abs_lat <= 60)).sum(),
        "Subarctic (60-66.5)": ((abs_lat > 60) & (abs_lat <= 66.5)).sum(),
        "Polar (66.5-90)": ((abs_lat > 66.5) & (abs_lat <= 90)).sum(),
    }
    for zone, count in zones.items():
        pct = count / len(df) * 100
        print(f"  {zone:30s}: {count:>8,} ({pct:.1f}%)")

    print("\n--- Air Quality Coverage ---")
    aq_cols = [c for c in df.columns if c.startswith("air_quality_")]
    for col in aq_cols:
        non_zero = (df[col] != 0).sum()
        pct = non_zero / len(df) * 100
        print(f"  {col:40s}: {non_zero:>8,} non-zero ({pct:.1f}%)")

    print("\n--- Duplicates Check ---")
    dupes = df.duplicated(subset=["location_name", "datetime_utc"]).sum()
    print(f"Duplicate (location, datetime) pairs: {dupes:,}")

    print("\n--- Top 10 Countries by Observations ---")
    print(df["country"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
