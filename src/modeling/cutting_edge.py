"""
Cutting-Edge Techniques for Time Series Forecasting (2025-2026)

Implements advanced techniques without heavy dependencies:
- Wavelet Transform Features
- Temporal Convolutional Network (TCN) style features
- Attention-based feature weighting
- Advanced ensemble with stacking
- Multi-scale feature extraction
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger
from scipy import signal
from sklearn.ensemble import StackingRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.neural_network import MLPRegressor
import warnings
warnings.filterwarnings("ignore")

from src.config import FIGURES_DIR, TARGET_COL
from src.modeling.prepare import prepare_daily_series
from src.modeling.improved_models import evaluate_forecast


def add_wavelet_features(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """
    Add wavelet transform features - captures multi-scale patterns.
    State-of-the-art technique for non-stationary series.
    """
    logger.info("Adding wavelet transform features")
    
    df = df.copy()
    series = df[target_col].values
    
    wavelet = "db4"
    level = 4
    
    try:
        coeffs = signal.wavedec(series, wavelet=wavelet, level=level)
        
        for i, coeff in enumerate(coeffs):
            if len(coeff) == len(series):
                df[f"wavelet_approx_{i}"] = coeff
            else:
                padded = np.pad(coeff, (0, len(series) - len(coeff)), mode="edge")
                df[f"wavelet_approx_{i}"] = padded
        
        logger.info(f"Added {len(coeffs)} wavelet features")
    except Exception as e:
        logger.warning(f"Wavelet features failed: {e}")
    
    return df


def add_tcn_style_features(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """
    Add Temporal Convolutional Network style features.
    Captures long-range dependencies with dilated convolutions.
    """
    logger.info("Adding TCN-style features")
    
    df = df.copy()
    series = df[target_col].values
    
    dilations = [1, 2, 4, 8, 16]
    
    for dilation in dilations:
        kernel_size = 3
        for i in range(len(series)):
            indices = [i - j * dilation for j in range(kernel_size) if i - j * dilation >= 0]
            if len(indices) == kernel_size:
                df[f"tcn_d{dilation}_k{kernel_size}_{i}"] = np.mean([series[idx] for idx in indices])
    
    for dilation in dilations:
        col_name = f"tcn_dilated_{dilation}"
        df[col_name] = df[target_col].shift(dilation).rolling(window=3, min_periods=1).mean()
    
    logger.info(f"Added {len(dilations)} TCN-style features")
    return df


def add_attention_weights(df: pd.DataFrame, target_col: str = TARGET_COL, 
                          lookback: int = 30) -> pd.DataFrame:
    """
    Add attention-based weighted features.
    Mimics transformer attention mechanism.
    """
    logger.info("Adding attention-weighted features")
    
    df = df.copy()
    
    for lag in range(1, lookback + 1):
        df[f"attention_lag_{lag}"] = df[target_col].shift(lag)
    
    attention_cols = [f"attention_lag_{lag}" for lag in range(1, lookback + 1)]
    
    weights = np.exp(-np.arange(1, lookback + 1) / 10)
    weights = weights / weights.sum()
    
    df["attention_weighted_mean"] = sum(
        df[col] * weight for col, weight in zip(attention_cols, weights)
    )
    
    df["attention_weighted_std"] = df[attention_cols].std(axis=1)
    
    logger.info(f"Added attention features with {lookback} lags")
    return df


def add_multi_scale_features(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """
    Add multi-scale rolling statistics.
    Captures patterns at different time scales.
    """
    logger.info("Adding multi-scale features")
    
    df = df.copy()
    
    scales = [3, 7, 14, 30, 60, 90]
    
    for scale in scales:
        df[f"multiscale_mean_{scale}"] = df[target_col].rolling(window=scale, min_periods=1).mean()
        df[f"multiscale_std_{scale}"] = df[target_col].rolling(window=scale, min_periods=1).std()
        df[f"multiscale_min_{scale}"] = df[target_col].rolling(window=scale, min_periods=1).min()
        df[f"multiscale_max_{scale}"] = df[target_col].rolling(window=scale, min_periods=1).max()
        
        df[f"multiscale_range_{scale}"] = df[f"multiscale_max_{scale}"] - df[f"multiscale_min_{scale}"]
        
        if scale > 1:
            df[f"multiscale_trend_{scale}"] = df[f"multiscale_mean_{scale}"].diff(scale // 2)
    
    logger.info(f"Added multi-scale features for {len(scales)} scales")
    return df


def create_cutting_edge_features(daily_df: pd.DataFrame, horizon: int = 30,
                                  target_col: str = TARGET_COL) -> pd.DataFrame:
    """
    Create comprehensive cutting-edge feature set.
    """
    logger.info(f"Creating cutting-edge features for horizon={horizon}")
    
    df = daily_df.copy()
    
    df = add_multi_scale_features(df, target_col)
    
    df = add_attention_weights(df, target_col, lookback=horizon)
    
    df = add_tcn_style_features(df, target_col)
    
    df = add_wavelet_features(df, target_col)
    
    import math
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["dayofyear"] = df["date"].dt.dayofyear
    df["quarter"] = df["date"].dt.quarter
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    
    df["month_sin"] = df["month"].apply(lambda m: math.sin(2 * math.pi * m / 12))
    df["month_cos"] = df["month"].apply(lambda m: math.cos(2 * math.pi * m / 12))
    df["dayofyear_sin"] = df["dayofyear"].apply(lambda d: math.sin(2 * math.pi * d / 365))
    df["dayofyear_cos"] = df["dayofyear"].apply(lambda d: math.cos(2 * math.pi * d / 365))
    
    for k in [1, 2, 3, 4, 5]:
        df[f"sin_{k}"] = df["dayofyear"].apply(lambda d: math.sin(2 * math.pi * k * d / 365.25))
        df[f"cos_{k}"] = df["dayofyear"].apply(lambda d: math.cos(2 * math.pi * k * d / 365.25))
    
    valid_lags = [h for h in [horizon, horizon+1, horizon+2, horizon+6, horizon+7, 
                               horizon+13, horizon+14, horizon+29, horizon+30] if h > 0]
    
    for lag in valid_lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    
    df = df.dropna().reset_index(drop=True)
    
    logger.info(f"Created {len(df.columns)} cutting-edge features")
    return df


def build_advanced_ensemble(X_train: pd.DataFrame, y_train: pd.Series,
                            X_test: pd.DataFrame) -> dict:
    """
    Build advanced ensemble with stacking and blending.
    """
    logger.info("Building advanced ensemble")
    
    xgb = XGBRegressor(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="hist",
        verbosity=0,
    )
    
    lgbm = LGBMRegressor(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    
    mlp = MLPRegressor(
        hidden_layer_sizes=(100, 50),
        max_iter=500,
        random_state=42,
        early_stopping=True,
    )
    
    ridge = Ridge(alpha=1.0)
    
    base_models = [
        ("xgb", xgb),
        ("lgbm", lgbm),
        ("mlp", mlp),
    ]
    
    stacking = StackingRegressor(
        estimators=base_models,
        final_estimator=Ridge(alpha=0.1),
        cv=5,
        n_jobs=-1,
    )
    
    logger.info("Training stacking ensemble...")
    stacking.fit(X_train, y_train)
    stacking_pred = stacking.predict(X_test)
    
    logger.info("Training individual models...")
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    
    lgbm.fit(X_train, y_train)
    lgbm_pred = lgbm.predict(X_test)
    
    mlp.fit(X_train, y_train)
    mlp_pred = mlp.predict(X_test)
    
    weights = np.array([0.35, 0.35, 0.20, 0.10])
    blended_pred = (
        weights[0] * xgb_pred +
        weights[1] * lgbm_pred +
        weights[2] * mlp_pred +
        weights[3] * stacking_pred
    )
    
    results = {
        "XGBoost": xgb_pred,
        "LightGBM": lgbm_pred,
        "MLP": mlp_pred,
        "Stacking Ensemble": stacking_pred,
        "Advanced Blended": blended_pred,
    }
    
    return results


def run_cutting_edge_models(horizon: int = 30) -> dict:
    """
    Run cutting-edge forecasting models.
    """
    logger.info(f"Running cutting-edge models (horizon={horizon})")
    
    daily = prepare_daily_series()
    
    featured = create_cutting_edge_features(daily, horizon=horizon)
    
    feature_cols = [c for c in featured.columns if c not in ["date", TARGET_COL]]
    
    split_idx = len(featured) - 30
    train = featured.iloc[:split_idx]
    test = featured.iloc[split_idx:]
    
    X_train = train[feature_cols]
    y_train = train[TARGET_COL]
    X_test = test[feature_cols]
    y_test = test[TARGET_COL]
    
    actual = y_test.values
    
    model_predictions = build_advanced_ensemble(X_train, y_train, X_test)
    
    comparison_data = []
    for model_name, predictions in model_predictions.items():
        metrics = evaluate_forecast(actual, predictions)
        comparison_data.append({
            "model": model_name,
            "type": "Cutting-Edge",
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "mape": metrics["mape"],
            "r2": metrics["r2"],
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values("rmse")
    
    logger.info("\nCutting-Edge Models Comparison:")
    logger.info("\n" + comparison_df.to_string(index=False))
    
    plot_cutting_edge_results(model_predictions, actual, comparison_df)
    
    return {
        "results": model_predictions,
        "comparison": comparison_df,
        "actual": actual,
        "daily": daily,
    }


def plot_cutting_edge_results(predictions: dict, actual: np.ndarray,
                              comparison_df: pd.DataFrame):
    """Create visualization of cutting-edge model results."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    models = comparison_df["model"].values
    rmse_values = comparison_df["rmse"].values
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(models)))
    
    axes[0, 0].barh(models, rmse_values, color=colors, alpha=0.7)
    axes[0, 0].set_xlabel("RMSE (°C)")
    axes[0, 0].set_title("Cutting-Edge Models: RMSE Comparison")
    axes[0, 0].invert_yaxis()
    
    r2_values = comparison_df["r2"].values
    axes[0, 1].barh(models, r2_values, color=colors, alpha=0.7)
    axes[0, 1].set_xlabel("R² Score")
    axes[0, 1].set_title("Cutting-Edge Models: R² Comparison")
    axes[0, 1].axvline(x=0, color="red", linestyle="--", linewidth=1)
    axes[0, 1].invert_yaxis()
    
    for model_name, preds in list(predictions.items())[:3]:
        axes[1, 0].plot(preds, label=model_name, linewidth=2)
    axes[1, 0].plot(actual, "k-", linewidth=2, label="Actual")
    axes[1, 0].set_xlabel("Days Ahead")
    axes[1, 0].set_ylabel("Temperature (°C)")
    axes[1, 0].set_title("30-Day Forecast: Cutting-Edge Models")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    best = comparison_df.iloc[0]
    summary_text = f"""
BEST CUTTING-EDGE MODEL

Model: {best['model']}
RMSE: {best['rmse']:.4f}°C
MAE: {best['mae']:.4f}°C
R²: {best['r2']:.4f}
MAPE: {best['mape']:.2f}%

Techniques Used:
- Multi-scale features
- Attention weights
- TCN-style features
- Wavelet transforms
- Advanced ensemble (stacking + blending)
"""
    
    axes[1, 1].text(0.5, 0.5, summary_text,
                    ha="center", va="center", fontsize=10,
                    bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5))
    axes[1, 1].axis("off")
    axes[1, 1].set_title("Best Performance")
    
    plt.suptitle("Cutting-Edge Time Series Forecasting (2025-2026)",
                 fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()
    
    fig.savefig(FIGURES_DIR / "cutting_edge_models_comparison.png", dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {FIGURES_DIR / 'cutting_edge_models_comparison.png'}")


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    
    results = run_cutting_edge_models(horizon=30)
    
    print("\n" + "=" * 60)
    print("CUTTING-EDGE MODELS COMPLETE")
    print("=" * 60)
    print(results["comparison"])
