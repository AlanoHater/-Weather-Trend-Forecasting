"""
Main pipeline orchestrator.
Runs the complete data processing and modeling workflow.
"""

import sys
import pandas as pd
from loguru import logger

from src.utils.logging import setup_logging
from src.data.load import load_raw_data, print_data_summary
from src.data.clean import clean_data, save_cleaned_data
from src.data.features import engineer_all_features, create_aggregate_daily
from src.config import RAW_DATASET_PATH, PROCESSED_DATA_DIR


def run_phase(phase: str, **kwargs) -> pd.DataFrame:
    if phase == "load":
        logger.info("=" * 60)
        logger.info("PHASE 1: LOADING DATA")
        logger.info("=" * 60)
        df = load_raw_data(kwargs.get("path"))
        print_data_summary(df)
        return df

    elif phase == "clean":
        logger.info("=" * 60)
        logger.info("PHASE 2: CLEANING DATA")
        logger.info("=" * 60)
        df = kwargs.get("df")
        if df is None:
            df = load_raw_data()
        cleaned = clean_data(df)
        save_cleaned_data(cleaned)
        return cleaned

    elif phase == "features":
        logger.info("=" * 60)
        logger.info("PHASE 3: FEATURE ENGINEERING")
        logger.info("=" * 60)
        df = kwargs.get("df")
        if df is None:
            from src.utils.io import load_dataframe
            df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")
        featured = engineer_all_features(df)
        return featured

    elif phase == "aggregate":
        logger.info("=" * 60)
        logger.info("PHASE 4: DAILY AGGREGATION")
        logger.info("=" * 60)
        df = kwargs.get("df")
        if df is None:
            from src.utils.io import load_dataframe
            df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")
        daily = create_aggregate_daily(df)
        from src.utils.io import save_dataframe
        save_dataframe(daily, PROCESSED_DATA_DIR / "daily_weather.parquet")
        return daily

    else:
        raise ValueError(f"Unknown phase: {phase}")


def run_full_pipeline(data_path: str = None) -> dict:
    setup_logging()
    logger.info("STARTING FULL PIPELINE")

    results = {}

    results["raw"] = run_phase("load", path=data_path)
    results["cleaned"] = run_phase("clean", df=results["raw"])
    results["featured"] = run_phase("features", df=results["cleaned"])
    results["daily"] = run_phase("aggregate", df=results["cleaned"])

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    for phase, df in results.items():
        logger.info(f"  {phase}: {df.shape[0]:,} rows x {df.shape[1]} cols")

    return results


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    run_full_pipeline(path)
