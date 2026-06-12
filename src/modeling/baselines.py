"""
Baseline models for comparison.
Naive and seasonal naive forecasts.
"""

import numpy as np
import pandas as pd
from loguru import logger


def naive_forecast(series: pd.Series, steps: int = 30) -> np.ndarray:
    """
    Naive forecast: copy the last known value.
    This is the simplest baseline - if your model can't beat this, it's useless.
    """
    last_value = series.iloc[-1]
    forecast = np.full(steps, last_value)
    logger.info(f"Naive forecast: {steps} steps at {last_value:.2f}")
    return forecast


def seasonal_naive_forecast(series: pd.Series, steps: int = 30,
                            period: int = 365) -> np.ndarray:
    """
    Seasonal naive: copy values from the same season last year.
    For weather data, this captures annual seasonality.
    """
    if len(series) < period + steps:
        logger.warning(f"Series too short for seasonal naive (need {period + steps}, have {len(series)})")
        return naive_forecast(series, steps)

    forecast = series.iloc[-period:-period + steps].values
    logger.info(f"Seasonal naive forecast: {steps} steps from {period} days ago")
    return forecast


def drift_forecast(series: pd.Series, steps: int = 30) -> np.ndarray:
    """
    Drift forecast: naive + linear trend.
    Captures both level and trend.
    """
    n = len(series)
    if n < 2:
        return naive_forecast(series, steps)

    last_value = series.iloc[-1]
    drift = (series.iloc[-1] - series.iloc[0]) / (n - 1)

    forecast = np.array([last_value + drift * (i + 1) for i in range(steps)])
    logger.info(f"Drift forecast: {steps} steps, drift={drift:.4f}/day")
    return forecast


def moving_average_forecast(series: pd.Series, steps: int = 30,
                            window: int = 30) -> np.ndarray:
    """
    Moving average forecast: use average of last N days.
    Smooths out noise.
    """
    if len(series) < window:
        window = len(series)

    avg = series.iloc[-window:].mean()
    forecast = np.full(steps, avg)
    logger.info(f"Moving average forecast: {steps} steps, window={window}, avg={avg:.2f}")
    return forecast


def get_all_baselines(series: pd.Series, steps: int = 30) -> dict:
    """Get all baseline forecasts for comparison."""
    baselines = {
        "naive": naive_forecast(series, steps),
        "seasonal_naive": seasonal_naive_forecast(series, steps),
        "drift": drift_forecast(series, steps),
        "moving_average_7": moving_average_forecast(series, steps, window=7),
        "moving_average_30": moving_average_forecast(series, steps, window=30),
    }
    return baselines
