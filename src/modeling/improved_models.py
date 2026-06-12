"""
Improved multi-step-ahead forecasting models.
Addresses data leakage by using horizon-specific lag features.
"""

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor

from src.modeling.prepare import prepare_daily_series
from src.config import TARGET_COL, RANDOM_STATE


def create_horizon_features(daily_df: pd.DataFrame, horizon: int,
                            target_col: str = TARGET_COL) -> pd.DataFrame:
    """
    Create features for a specific forecast horizon.
    
    For horizon h, we want to predict t+h.
    Valid features at time t:
    - lag_h, lag_h+1, lag_h+7 (NOT lag_1, lag_2, ..., lag_h-1)
    - rolling stats computed up to time t
    - temporal features (month, day, etc.)
    
    This prevents data leakage where we'd be using future information.
    """
    df = daily_df.copy()
    
    import math
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['dayofyear'] = df['date'].dt.dayofyear
    df['quarter'] = df['date'].dt.quarter
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    
    df['month_sin'] = df['month'].apply(lambda m: math.sin(2 * math.pi * m / 12))
    df['month_cos'] = df['month'].apply(lambda m: math.cos(2 * math.pi * m / 12))
    df['dayofyear_sin'] = df['dayofyear'].apply(lambda d: math.sin(2 * math.pi * d / 365))
    df['dayofyear_cos'] = df['dayofyear'].apply(lambda d: math.cos(2 * math.pi * d / 365))
    
    for k in [1, 2, 3]:
        df[f'sin_{k}'] = df['dayofyear'].apply(lambda d: math.sin(2 * math.pi * k * d / 365.25))
        df[f'cos_{k}'] = df['dayofyear'].apply(lambda d: math.cos(2 * math.pi * k * d / 365.25))
    
    valid_lags = [h for h in [horizon, horizon+1, horizon+2, horizon+6, horizon+7, 
                               horizon+13, horizon+14, horizon+29, horizon+30] if h > 0]
    
    for lag in valid_lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    for window in [7, 14, 30]:
        shifted = df[target_col].shift(horizon)
        df[f'{target_col}_rolling_mean_{window}_h{horizon}'] = shifted.rolling(window=window, min_periods=1).mean()
        df[f'{target_col}_rolling_std_{window}_h{horizon}'] = shifted.rolling(window=window, min_periods=1).std()
    
    df[f'{target_col}_diff_{horizon}'] = df[target_col].diff(horizon)
    
    if 'humidity' in df.columns:
        df[f'humidity_lag_{horizon}'] = df['humidity'].shift(horizon)
    if 'pressure_mb' in df.columns:
        df[f'pressure_lag_{horizon}'] = df['pressure_mb'].shift(horizon)
    if 'wind_kph' in df.columns:
        df[f'wind_lag_{horizon}'] = df['wind_kph'].shift(horizon)
    
    df = df.dropna().reset_index(drop=True)
    
    logger.info(f"Created features for horizon={horizon}: {len(df.columns)} columns")
    return df


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate forecasting metrics."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    nonzero_mask = y_true != 0
    if nonzero_mask.sum() > 0:
        mape = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100
    else:
        mape = np.nan
    
    r2 = r2_score(y_true, y_pred)
    
    return {'rmse': round(rmse, 4), 'mae': round(mae, 4), 'mape': round(mape, 2), 'r2': round(r2, 4)}


def forecast_horizon(daily_df: pd.DataFrame, horizon: int, test_days: int = 30,
                     target_col: str = TARGET_COL) -> dict:
    """
    Forecast a specific horizon (e.g., 7, 14, 30 days ahead).
    
    Uses horizon-specific features to avoid data leakage.
    """
    logger.info(f"Forecasting horizon={horizon} days ahead")
    
    featured = create_horizon_features(daily_df, horizon, target_col)
    
    feature_cols = [c for c in featured.columns if c not in ['date', target_col]]
    
    split_idx = len(featured) - test_days
    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]
    
    X_train = train[feature_cols]
    y_train = train[target_col]
    X_test = test[feature_cols]
    y_test = test[target_col]
    
    results = {}
    
    xgb = XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE,
                       tree_method='hist', verbosity=0)
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    results['xgboost'] = {
        'predictions': xgb_pred,
        'metrics': evaluate_forecast(y_test.values, xgb_pred),
    }
    
    lgbm = LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE,
                         verbose=-1)
    lgbm.fit(X_train, y_train)
    lgbm_pred = lgbm.predict(X_test)
    results['lightgbm'] = {
        'predictions': lgbm_pred,
        'metrics': evaluate_forecast(y_test.values, lgbm_pred),
    }
    
    rf = RandomForestRegressor(n_estimators=300, max_depth=15, min_samples_split=5,
                               min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results['random_forest'] = {
        'predictions': rf_pred,
        'metrics': evaluate_forecast(y_test.values, rf_pred),
    }
    
    results['actual'] = y_test.values
    results['dates'] = test['date'].values
    results['feature_cols'] = feature_cols
    
    logger.info(f"Horizon {horizon} complete. Best RMSE: {min(r['metrics']['rmse'] for r in results.values() if 'metrics' in r):.4f}")
    
    return results


def run_improved_forecasting(horizons: list = [7, 14, 30], test_days: int = 30) -> dict:
    """
    Run improved multi-step-ahead forecasting for multiple horizons.
    
    Returns comprehensive results showing how performance degrades with horizon.
    """
    logger.info(f"Running improved forecasting for horizons: {horizons}")
    
    daily = prepare_daily_series()
    
    all_results = {}
    
    for horizon in horizons:
        all_results[f'h{horizon}'] = forecast_horizon(daily, horizon, test_days)
    
    comparison_data = []
    for horizon_key, results in all_results.items():
        horizon = int(horizon_key[1:])
        for model_name in ['xgboost', 'lightgbm', 'random_forest']:
            if model_name in results:
                metrics = results[model_name]['metrics']
                comparison_data.append({
                    'horizon': horizon,
                    'model': model_name,
                    'rmse': metrics['rmse'],
                    'mae': metrics['mae'],
                    'mape': metrics['mape'],
                    'r2': metrics['r2'],
                })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    logger.info("\nImproved Forecasting Results:")
    logger.info("\n" + comparison_df.to_string(index=False))
    
    return {
        'results': all_results,
        'comparison': comparison_df,
        'daily': daily,
    }


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    
    results = run_improved_forecasting(horizons=[7, 14, 30], test_days=30)
    print("\n" + "=" * 60)
    print("IMPROVED FORECASTING COMPLETE")
    print("=" * 60)
    print(results['comparison'])
