"""
Model evaluation module.
Provides metrics computation, comparison, and visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger

from src.config import FIGURES_DIR


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]

    if len(y_true) == 0:
        return {"rmse": np.nan, "mae": np.nan, "mape": np.nan, "r2": np.nan}

    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))

    nonzero_mask = y_true != 0
    if nonzero_mask.sum() > 0:
        mape = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100
    else:
        mape = np.nan

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4),
    }


def compare_models(results: dict, y_test: np.ndarray) -> pd.DataFrame:
    metrics_list = []
    for name, result in results.items():
        preds = result["predictions"]
        metrics = calculate_metrics(y_test, preds)
        metrics["model"] = name
        metrics_list.append(metrics)

    comparison = pd.DataFrame(metrics_list)
    comparison = comparison.sort_values("rmse")
    logger.info("Model comparison:\n" + comparison.to_string(index=False))
    return comparison


def plot_model_comparison(comparison: pd.DataFrame, save: bool = True) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = ["rmse", "mae", "mape", "r2"]
    titles = ["RMSE (Lower is Better)", "MAE (Lower is Better)",
              "MAPE % (Lower is Better)", "R² Score (Higher is Better)"]
    colors = ["#F44336", "#FF9800", "#9C27B0", "#4CAF50"]

    for ax, metric, title, color in zip(axes.flat, metrics, titles, colors):
        data = comparison.sort_values(metric, ascending=(metric != "r2"))
        bars = ax.barh(data["model"], data[metric], color=color, alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel(metric.upper())
        for bar, val in zip(bars, data[metric]):
            ax.text(bar.get_width() + bar.get_width() * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)

    plt.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "model_comparison.png", bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure: {FIGURES_DIR / 'model_comparison.png'}")
    return fig


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                   model_name: str = "Model", save: bool = True) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    residuals = y_true - y_pred

    axes[0].scatter(y_pred, residuals, alpha=0.3, s=5, color="#2196F3")
    axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title(f"{model_name} - Residuals vs Predicted")

    sns.histplot(residuals, bins=50, kde=True, ax=axes[1], color="#2196F3")
    axes[1].axvline(x=0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title(f"{model_name} - Residuals Distribution")
    axes[1].set_xlabel("Residuals")

    from scipy import stats
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals[~np.isnan(residuals)], dist="norm")
    axes[2].scatter(osm, osr, s=5, alpha=0.5, color="#2196F3")
    axes[2].plot(osm, slope * np.array(osm) + intercept, "r-", linewidth=1)
    axes[2].set_title(f"{model_name} - Q-Q Plot")
    axes[2].set_xlabel("Theoretical Quantiles")
    axes[2].set_ylabel("Sample Quantiles")

    plt.suptitle(f"{model_name} - Residual Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save:
        safe_name = model_name.replace(" ", "_").lower()
        fig.savefig(FIGURES_DIR / f"residuals_{safe_name}.png", bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure: {FIGURES_DIR / f'residuals_{safe_name}.png'}")
    return fig
