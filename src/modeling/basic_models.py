"""
Basic forecasting models: ARIMA, Prophet, and Linear Regression.
"""

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.modeling.prepare import prepare_daily_series, create_train_test_split, create_forecasting_features
from src.config import TARGET_COL, FIGURES_DIR


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "mape": round(mape, 2), "r2": round(r2, 4)}


def run_arima_forecast(daily_df: pd.DataFrame,
                       target_col: str = TARGET_COL,
                       test_days: int = 30,
                       order: tuple = (1, 1, 1),
                       seasonal_order: tuple = (1, 1, 1, 7)) -> dict:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    logger.info(f"Fitting SARIMA{order}x{seasonal_order}...")

    train = daily_df.iloc[:-test_days][target_col]
    test = daily_df.iloc[-test_days:][target_col]

    model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    results = model.fit(disp=False)

    forecast = results.get_forecast(steps=test_days)
    pred = forecast.predicted_mean.values
    conf_int = forecast.conf_int()

    metrics = evaluate_forecast(test.values, pred)
    logger.info(f"SARIMA metrics: {metrics}")

    return {
        "model_name": f"SARIMA{order}x{seasonal_order}",
        "predictions": pred,
        "actual": test.values,
        "dates": test.index,
        "metrics": metrics,
        "conf_int_lower": conf_int.iloc[:, 0].values,
        "conf_int_upper": conf_int.iloc[:, 1].values,
    }


def run_prophet_forecast(daily_df: pd.DataFrame,
                         target_col: str = TARGET_COL,
                         test_days: int = 30) -> dict:
    from prophet import Prophet

    logger.info("Fitting Prophet model...")

    prophet_df = daily_df[["date", target_col]].rename(columns={"date": "ds", target_col: "y"})
    train_df = prophet_df.iloc[:-test_days]
    test_df = prophet_df.iloc[-test_days:]

    m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                daily_seasonality=False, changepoint_prior_scale=0.05)
    m.fit(train_df)

    future = m.make_future_dataframe(periods=test_days)
    forecast = m.predict(future)

    pred = forecast.iloc[-test_days:]["yhat"].values
    actual = test_df["y"].values

    metrics = evaluate_forecast(actual, pred)
    logger.info(f"Prophet metrics: {metrics}")

    return {
        "model_name": "Prophet",
        "predictions": pred,
        "actual": actual,
        "dates": test_df.index,
        "metrics": metrics,
        "prophet_model": m,
        "forecast_df": forecast,
    }


def run_regression_forecast(daily_df: pd.DataFrame,
                            target_col: str = TARGET_COL,
                            test_days: int = 30) -> dict:
    logger.info("Fitting Ridge Regression with temporal features...")

    featured = create_forecasting_features(daily_df, target_col)

    feature_cols = [c for c in featured.columns if c not in ["date", target_col]]
    split_idx = len(featured) - test_days

    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]

    X_train = train[feature_cols]
    y_train = train[target_col]
    X_test = test[feature_cols]
    y_test = test[target_col]

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    actual = y_test.values

    metrics = evaluate_forecast(actual, pred)
    logger.info(f"Ridge Regression metrics: {metrics}")

    return {
        "model_name": "Ridge Regression",
        "predictions": pred,
        "actual": actual,
        "dates": test["date"].values,
        "metrics": metrics,
        "model": model,
        "feature_cols": feature_cols,
        "feature_importance": dict(zip(feature_cols, np.abs(model.coef_))),
    }


def run_all_basic_models(location: str = None, test_days: int = 30) -> dict:
    logger.info(f"Running all basic models for location: {location or 'Global Average'}")

    daily = prepare_daily_series(location=location)

    results = {}

    try:
        results["sarima"] = run_arima_forecast(daily, test_days=test_days)
    except Exception as e:
        logger.error(f"SARIMA failed: {e}")

    try:
        results["prophet"] = run_prophet_forecast(daily, test_days=test_days)
    except Exception as e:
        logger.error(f"Prophet failed: {e}")

    try:
        results["ridge"] = run_regression_forecast(daily, test_days=test_days)
    except Exception as e:
        logger.error(f"Ridge failed: {e}")

    comparison = pd.DataFrame({name: r["metrics"] for name, r in results.items()}).T
    comparison = comparison.sort_values("rmse")
    logger.info("\nModel Comparison:\n" + comparison.to_string())

    return {"results": results, "comparison": comparison, "daily": daily}


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()

    results = run_all_basic_models(test_days=30)
    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)
    print(results["comparison"])
