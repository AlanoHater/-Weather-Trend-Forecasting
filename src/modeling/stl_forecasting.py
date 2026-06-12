"""
STL Decomposition + Component-wise Forecasting.
Handles non-stationary time series by decomposing into trend, seasonal, and residual components.
"""

import numpy as np
import pandas as pd
from loguru import logger
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def stl_decomposition(series: pd.Series, period: int = 365) -> dict:
    """
    Decompose time series using STL (Seasonal and Trend decomposition using Loess).
    
    Returns:
        dict with keys: 'trend', 'seasonal', 'residual', 'observed'
    """
    logger.info(f"STL decomposition with period={period}")
    
    stl = STL(series, period=period, robust=True)
    result = stl.fit()
    
    decomposition = {
        'trend': result.trend,
        'seasonal': result.seasonal,
        'residual': result.resid,
        'observed': result.observed,
    }
    
    logger.info(f"Decomposition complete. Trend range: [{result.trend.min():.2f}, {result.trend.max():.2f}]")
    return decomposition


def forecast_trend(trend: pd.Series, steps: int = 30) -> np.ndarray:
    """
    Forecast trend component using Holt's linear method (no seasonality).
    """
    trend_clean = trend.dropna()
    
    if len(trend_clean) < 10:
        logger.warning("Trend series too short, using naive")
        return np.full(steps, trend_clean.iloc[-1])
    
    model = ExponentialSmoothing(
        trend_clean,
        trend='add',
        seasonal=None,
        damped_trend=True,
    )
    
    try:
        fit = model.fit(optimized=True)
        forecast = fit.forecast(steps)
        logger.info(f"Trend forecast: {steps} steps")
        return forecast.values
    except Exception as e:
        logger.error(f"Trend forecasting failed: {e}")
        return np.full(steps, trend_clean.iloc[-1])


def forecast_seasonal(seasonal: pd.Series, steps: int = 30, period: int = 365) -> np.ndarray:
    """
    Forecast seasonal component by repeating the last full seasonal cycle.
    """
    if len(seasonal) < period:
        logger.warning(f"Seasonal series shorter than period ({len(seasonal)} < {period})")
        last_cycle = seasonal.iloc[-period:].values
    else:
        last_cycle = seasonal.iloc[-period:].values
    
    n_repeats = (steps // period) + 1
    forecast = np.tile(last_cycle, n_repeats)[:steps]
    
    logger.info(f"Seasonal forecast: {steps} steps (repeating last {period} days)")
    return forecast


def forecast_residual(residual: pd.Series, steps: int = 30) -> np.ndarray:
    """
    Forecast residual component using ARIMA or moving average.
    Residuals should be roughly stationary and unpredictable, so simple methods work.
    """
    residual_clean = residual.dropna()
    
    if len(residual_clean) < 30:
        logger.warning("Residual series too short, using mean")
        return np.full(steps, residual_clean.mean())
    
    try:
        from statsmodels.tsa.arima.model import ARIMA
        
        model = ARIMA(residual_clean, order=(1, 0, 1))
        fit = model.fit()
        forecast = fit.forecast(steps)
        
        logger.info(f"Residual forecast: {steps} steps (ARIMA(1,0,1))")
        return forecast.values
    except Exception as e:
        logger.warning(f"ARIMA failed for residuals ({e}), using moving average")
        ma_window = min(30, len(residual_clean))
        ma_value = residual_clean.iloc[-ma_window:].mean()
        return np.full(steps, ma_value)


def stl_forecast(series: pd.Series, steps: int = 30, period: int = 365) -> dict:
    """
    Complete STL forecasting pipeline:
    1. Decompose series into trend, seasonal, residual
    2. Forecast each component separately
    3. Recombine: forecast = trend + seasonal + residual
    
    Returns:
        dict with keys: 'forecast', 'trend', 'seasonal', 'residual', 'decomposition'
    """
    logger.info(f"STL forecasting: {steps} steps ahead")
    
    decomposition = stl_decomposition(series, period=period)
    
    trend_forecast = forecast_trend(decomposition['trend'], steps)
    seasonal_forecast = forecast_seasonal(decomposition['seasonal'], steps, period)
    residual_forecast = forecast_residual(decomposition['residual'], steps)
    
    final_forecast = trend_forecast + seasonal_forecast + residual_forecast
    
    result = {
        'forecast': final_forecast,
        'trend': trend_forecast,
        'seasonal': seasonal_forecast,
        'residual': residual_forecast,
        'decomposition': decomposition,
    }
    
    logger.info(f"STL forecast complete. Mean forecast: {final_forecast.mean():.2f}")
    return result


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    from src.modeling.prepare import prepare_daily_series
    from src.config import TARGET_COL
    
    setup_logging()
    
    daily = prepare_daily_series()
    series = daily[TARGET_COL]
    
    result = stl_forecast(series, steps=30)
    
    print("\nSTL Forecast Results:")
    print(f"Forecast shape: {result['forecast'].shape}")
    print(f"Forecast mean: {result['forecast'].mean():.2f}")
    print(f"Forecast std: {result['forecast'].std():.2f}")
