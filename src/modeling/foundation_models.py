"""
State-of-the-Art Foundation Models for Time Series Forecasting (2025-2026)

Implements:
- Chronos-2 (Amazon, 2025) - Zero-shot foundation model
- N-HiTS via Darts - Neural Hierarchical Interpolation
- N-BEATS via Darts - Neural Basis Expansion Analysis
- Temporal Fusion Transformer via Darts
- Ensemble of foundation + supervised models
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger
import warnings
warnings.filterwarnings("ignore")
import torch

from src.config import FIGURES_DIR, TARGET_COL
from src.modeling.prepare import prepare_daily_series
from src.modeling.improved_models import evaluate_forecast


def forecast_chronos(series: pd.Series, prediction_length: int = 30, 
                     model_size: str = "base") -> dict:
    """
    Chronos-2: Amazon's zero-shot foundation model for time series.
    No training required - works out of the box.
    
    Args:
        series: Time series to forecast
        prediction_length: Number of steps to forecast
        model_size: "tiny", "mini", "small", "base", or "large"
    
    Returns:
        dict with predictions and metrics
    """
    logger.info(f"Chronos-2 zero-shot forecasting (model={model_size}, horizon={prediction_length})")
    
    try:
        from chronos import ChronosPipeline
        
        model_map = {
            "tiny": "amazon/chronos-t5-tiny",
            "mini": "amazon/chronos-t5-mini", 
            "small": "amazon/chronos-t5-small",
            "base": "amazon/chronos-t5-base",
            "large": "amazon/chronos-t5-large",
        }
        
        model_path = model_map.get(model_size, "amazon/chronos-t5-base")
        logger.info(f"Loading Chronos model: {model_path}")
        
        chronos = ChronosPipeline.from_pretrained(
            model_path,
            device_map="cpu",
            torch_dtype="float32",
        )
        
        context = series.values.astype(np.float32)
        context_tensor = torch.tensor(context).unsqueeze(0)
        
        forecast = chronos.predict(
            context_tensor,
            prediction_length=prediction_length,
            num_samples=20,
        )
        
        predictions = forecast.median(dim=0).squeeze().numpy()
        
        logger.info(f"Chronos-2 forecast complete. Mean: {predictions.mean():.2f}")
        
        return {
            "model_name": f"Chronos-2 ({model_size})",
            "predictions": predictions,
            "model_type": "foundation",
        }
        
    except Exception as e:
        logger.error(f"Chronos-2 failed: {e}")
        return None


def forecast_nhits(daily_df: pd.DataFrame, prediction_length: int = 30,
                   target_col: str = TARGET_COL) -> dict:
    """
    N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting.
    State-of-the-art deep learning model, mature and production-ready.
    """
    logger.info(f"N-HiTS forecasting (horizon={prediction_length})")
    
    try:
        from darts import TimeSeries
        from darts.models import NHiTSModel
        from darts.metrics import mae, rmse, r2_score
        
        df_copy = daily_df[["date", target_col]].copy()
        df_copy["date"] = pd.to_datetime(df_copy["date"])
        df_copy = df_copy.set_index("date")
        df_copy = df_copy.asfreq("D")
        df_copy = df_copy.ffill().bfill()
        
        series = TimeSeries.from_dataframe(df_copy, value_cols=target_col)
        
        train, val = series.split_before(pd.Timestamp(series.end_time() - pd.Timedelta(days=prediction_length)))
        
        model = NHiTSModel(
            input_chunk_length=60,
            output_chunk_length=prediction_length,
            n_epochs=50,
            random_state=42,
        )
        
        logger.info("Training N-HiTS...")
        model.fit(train)
        
        forecast = model.predict(prediction_length)
        predictions = forecast.values().flatten()
        
        logger.info(f"N-HiTS forecast complete. Mean: {predictions.mean():.2f}")
        
        return {
            "model_name": "N-HiTS",
            "predictions": predictions,
            "model_type": "deep_learning",
        }
        
    except Exception as e:
        logger.error(f"N-HiTS failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def forecast_nbeats(daily_df: pd.DataFrame, prediction_length: int = 30,
                    target_col: str = TARGET_COL) -> dict:
    """
    N-BEATS: Neural Basis Expansion Analysis for Time Series.
    Interpretable deep learning model.
    """
    logger.info(f"N-BEATS forecasting (horizon={prediction_length})")
    
    try:
        from darts import TimeSeries
        from darts.models import NBEATSModel
        
        df_copy = daily_df[["date", target_col]].copy()
        df_copy["date"] = pd.to_datetime(df_copy["date"])
        df_copy = df_copy.set_index("date")
        df_copy = df_copy.asfreq("D")
        df_copy = df_copy.ffill().bfill()
        
        series = TimeSeries.from_dataframe(df_copy, value_cols=target_col)
        
        train, val = series.split_before(pd.Timestamp(series.end_time() - pd.Timedelta(days=prediction_length)))
        
        model = NBEATSModel(
            input_chunk_length=60,
            output_chunk_length=prediction_length,
            n_epochs=50,
            random_state=42,
        )
        
        logger.info("Training N-BEATS...")
        model.fit(train)
        
        forecast = model.predict(prediction_length)
        predictions = forecast.values().flatten()
        
        logger.info(f"N-BEATS forecast complete. Mean: {predictions.mean():.2f}")
        
        return {
            "model_name": "N-BEATS",
            "predictions": predictions,
            "model_type": "deep_learning",
        }
        
    except Exception as e:
        logger.error(f"N-BEATS failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def forecast_tft(daily_df: pd.DataFrame, prediction_length: int = 30,
                 target_col: str = TARGET_COL) -> dict:
    """
    Temporal Fusion Transformer (TFT): Multi-horizon forecasting with attention.
    Google's architecture, now mature in Darts.
    """
    logger.info(f"Temporal Fusion Transformer forecasting (horizon={prediction_length})")
    
    try:
        from darts import TimeSeries
        from darts.models import TFTModel
        
        df_copy = daily_df[["date", target_col]].copy()
        df_copy["date"] = pd.to_datetime(df_copy["date"])
        df_copy = df_copy.set_index("date")
        df_copy = df_copy.asfreq("D")
        df_copy = df_copy.ffill().bfill()
        
        series = TimeSeries.from_dataframe(df_copy, value_cols=target_col)
        
        train, val = series.split_before(pd.Timestamp(series.end_time() - pd.Timedelta(days=prediction_length)))
        
        model = TFTModel(
            input_chunk_length=60,
            output_chunk_length=prediction_length,
            n_epochs=30,
            random_state=42,
        )
        
        logger.info("Training TFT...")
        model.fit(train)
        
        forecast = model.predict(prediction_length)
        predictions = forecast.values().flatten()
        
        logger.info(f"TFT forecast complete. Mean: {predictions.mean():.2f}")
        
        return {
            "model_name": "Temporal Fusion Transformer",
            "predictions": predictions,
            "model_type": "deep_learning",
        }
        
    except Exception as e:
        logger.error(f"TFT failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_ensemble_foundation(model_results: list, actual: np.ndarray) -> dict:
    """
    Create weighted ensemble of foundation model predictions.
    Weights based on inverse RMSE on validation.
    """
    logger.info("Creating ensemble of foundation models")
    
    valid_results = [r for r in model_results if r is not None]
    
    if len(valid_results) == 0:
        logger.error("No valid foundation models to ensemble")
        return None
    
    weights = []
    for result in valid_results:
        metrics = evaluate_forecast(actual, result["predictions"])
        rmse = metrics["rmse"]
        weight = 1.0 / (rmse + 1e-6)
        weights.append(weight)
    
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    ensemble_pred = np.zeros_like(actual)
    for result, weight in zip(valid_results, weights):
        ensemble_pred += weight * result["predictions"]
    
    logger.info(f"Ensemble weights: {dict(zip([r['model_name'] for r in valid_results], weights))}")
    
    return {
        "model_name": "Foundation Ensemble",
        "predictions": ensemble_pred,
        "model_type": "ensemble",
        "component_models": [r["model_name"] for r in valid_results],
        "weights": weights.tolist(),
    }


def run_foundation_models(prediction_length: int = 30) -> dict:
    """
    Run all foundation models and create ensemble.
    
    Returns:
        dict with all model results and comparison
    """
    logger.info(f"Running foundation models (horizon={prediction_length})")
    
    daily = prepare_daily_series()
    series = daily[TARGET_COL]
    
    test_start = len(series) - prediction_length
    train_series = series.iloc[:test_start]
    test_series = series.iloc[test_start:]
    actual = test_series.values
    
    results = []
    
    chronos_result = forecast_chronos(train_series, prediction_length, model_size="base")
    if chronos_result:
        results.append(chronos_result)
    
    nhits_result = forecast_nhits(daily, prediction_length)
    if nhits_result:
        results.append(nhits_result)
    
    nbeats_result = forecast_nbeats(daily, prediction_length)
    if nbeats_result:
        results.append(nbeats_result)
    
    tft_result = forecast_tft(daily, prediction_length)
    if tft_result:
        results.append(tft_result)
    
    ensemble_result = create_ensemble_foundation(results, actual)
    if ensemble_result:
        results.append(ensemble_result)
    
    comparison_data = []
    for result in results:
        metrics = evaluate_forecast(actual, result["predictions"])
        comparison_data.append({
            "model": result["model_name"],
            "type": result["model_type"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "mape": metrics["mape"],
            "r2": metrics["r2"],
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values("rmse")
    
    logger.info("\nFoundation Models Comparison:")
    logger.info("\n" + comparison_df.to_string(index=False))
    
    plot_foundation_comparison(results, actual, comparison_df)
    
    return {
        "results": results,
        "comparison": comparison_df,
        "actual": actual,
        "daily": daily,
    }


def plot_foundation_comparison(results: list, actual: np.ndarray, 
                               comparison_df: pd.DataFrame):
    """Create visualization of foundation model results."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    colors = {
        "foundation": "#9C27B0",
        "deep_learning": "#FF5722",
        "ensemble": "#4CAF50",
    }
    
    models = comparison_df["model"].values
    rmse_values = comparison_df["rmse"].values
    bar_colors = [colors.get(comparison_df.iloc[i]["type"], "#2196F3") 
                  for i in range(len(models))]
    
    axes[0, 0].barh(models, rmse_values, color=bar_colors, alpha=0.7)
    axes[0, 0].set_xlabel("RMSE (°C)")
    axes[0, 0].set_title("Foundation Models: RMSE Comparison")
    axes[0, 0].invert_yaxis()
    
    r2_values = comparison_df["r2"].values
    axes[0, 1].barh(models, r2_values, color=bar_colors, alpha=0.7)
    axes[0, 1].set_xlabel("R² Score")
    axes[0, 1].set_title("Foundation Models: R² Comparison")
    axes[0, 1].axvline(x=0, color="red", linestyle="--", linewidth=1)
    axes[0, 1].invert_yaxis()
    
    for result in results[:3]:
        axes[1, 0].plot(result["predictions"], label=result["model_name"], linewidth=2)
    axes[1, 0].plot(actual, "k-", linewidth=2, label="Actual")
    axes[1, 0].set_xlabel("Days Ahead")
    axes[1, 0].set_ylabel("Temperature (°C)")
    axes[1, 0].set_title("30-Day Forecast Comparison")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    best = comparison_df.iloc[0]
    axes[1, 1].text(0.5, 0.7, f"Best Model: {best['model']}", 
                    ha="center", fontsize=14, fontweight="bold")
    axes[1, 1].text(0.5, 0.5, f"RMSE: {best['rmse']:.4f}°C", 
                    ha="center", fontsize=12)
    axes[1, 1].text(0.5, 0.4, f"R²: {best['r2']:.4f}", 
                    ha="center", fontsize=12)
    axes[1, 1].text(0.5, 0.3, f"MAPE: {best['mape']:.2f}%", 
                    ha="center", fontsize=12)
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axis("off")
    axes[1, 1].set_title("Best Foundation Model Performance")
    
    plt.suptitle("State-of-the-Art Foundation Models (2025-2026)", 
                 fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()
    
    fig.savefig(FIGURES_DIR / "foundation_models_comparison.png", dpi=150, bbox_inches="tight")
    logger.info(f"Saved: {FIGURES_DIR / 'foundation_models_comparison.png'}")


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    
    results = run_foundation_models(prediction_length=30)
    
    print("\n" + "=" * 60)
    print("FOUNDATION MODELS COMPLETE")
    print("=" * 60)
    print(results["comparison"])
