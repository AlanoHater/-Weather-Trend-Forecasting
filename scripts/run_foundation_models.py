"""Execute foundation models and compare with previous results."""

import matplotlib
matplotlib.use("Agg")

import warnings
warnings.filterwarnings("ignore")

from src.utils.logging import setup_logging
from src.modeling.foundation_models import run_foundation_models
from src.modeling.prepare import prepare_daily_series
from src.modeling.improved_models import evaluate_forecast
from src.config import TARGET_COL, FIGURES_DIR

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

setup_logging()

print("=" * 60)
print("FOUNDATION MODELS - STATE OF THE ART 2025-2026")
print("=" * 60)

foundation_results = run_foundation_models(prediction_length=30)

print("\n" + "=" * 60)
print("FOUNDATION MODELS RESULTS")
print("=" * 60)
print(foundation_results["comparison"].to_string(index=False))

daily = prepare_daily_series()
series = daily[TARGET_COL]
test_series = series.iloc[-30:]
actual = test_series.values

previous_results = {
    "LightGBM (h=30)": {"rmse": 0.4613, "mae": 0.3543, "r2": 0.5461},
    "Random Forest (h=7)": {"rmse": 0.5362, "mae": 0.3665, "r2": 0.3867},
    "XGBoost (h=7)": {"rmse": 0.6017, "mae": 0.4298, "r2": 0.2276},
    "Moving Average 30": {"rmse": 0.6847, "mae": 0.5835, "r2": 0.0000},
    "Naive": {"rmse": 0.7085, "mae": 0.5259, "r2": -0.0708},
}

comparison_data = []

for model, metrics in previous_results.items():
    comparison_data.append({
        "model": model,
        "type": "Previous Best",
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
    })

for _, row in foundation_results["comparison"].iterrows():
    comparison_data.append({
        "model": row["model"],
        "type": row["type"],
        "rmse": row["rmse"],
        "mae": row["mae"],
        "r2": row["r2"],
    })

full_comparison = pd.DataFrame(comparison_data)
full_comparison = full_comparison.sort_values("rmse")

print("\n" + "=" * 60)
print("COMPLETE COMPARISON: Previous vs Foundation Models")
print("=" * 60)
print(full_comparison.to_string(index=False))

best_previous = full_comparison[full_comparison["type"] == "Previous Best"].iloc[0]
best_foundation = full_comparison[full_comparison["type"] != "Previous Best"].iloc[0]

improvement = ((best_previous["rmse"] - best_foundation["rmse"]) / best_previous["rmse"]) * 100

print("\n" + "=" * 60)
print("IMPROVEMENT ANALYSIS")
print("=" * 60)
print(f"Best Previous Model: {best_previous['model']}")
print(f"  RMSE: {best_previous['rmse']:.4f}°C")
print(f"  R²: {best_previous['r2']:.4f}")
print()
print(f"Best Foundation Model: {best_foundation['model']}")
print(f"  RMSE: {best_foundation['rmse']:.4f}°C")
print(f"  R²: {best_foundation['r2']:.4f}")
print()
print(f"Improvement: {improvement:.1f}% RMSE reduction")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

colors = {
    "Previous Best": "#FF9800",
    "foundation": "#9C27B0",
    "deep_learning": "#FF5722",
    "ensemble": "#4CAF50",
}

models = full_comparison["model"].values
rmse_values = full_comparison["rmse"].values
bar_colors = [colors.get(full_comparison.iloc[i]["type"], "#2196F3") 
              for i in range(len(models))]

axes[0, 0].barh(models, rmse_values, color=bar_colors, alpha=0.7)
axes[0, 0].set_xlabel("RMSE (°C)")
axes[0, 0].set_title("All Models: RMSE Comparison (Lower is Better)")
axes[0, 0].invert_yaxis()

r2_values = full_comparison["r2"].values
axes[0, 1].barh(models, r2_values, color=bar_colors, alpha=0.7)
axes[0, 1].set_xlabel("R² Score")
axes[0, 1].set_title("All Models: R² Comparison (Higher is Better)")
axes[0, 1].axvline(x=0, color="red", linestyle="--", linewidth=1)
axes[0, 1].invert_yaxis()

for result in foundation_results["results"][:3]:
    axes[1, 0].plot(result["predictions"], label=result["model_name"], linewidth=2)
axes[1, 0].plot(actual, "k-", linewidth=2, label="Actual")
axes[1, 0].set_xlabel("Days Ahead")
axes[1, 0].set_ylabel("Temperature (°C)")
axes[1, 0].set_title("30-Day Forecast: Foundation Models")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

summary_text = f"""
EVOLUTION SUMMARY

Phase 1: Original Models (with issues)
  - Ridge R²=1.0 (data leakage)
  - Prophet R²=-0.45
  - SARIMA R²=-2.36

Phase 2: Improved Models
  - LightGBM h=30: RMSE=0.461, R²=0.546
  - Random Forest h=7: RMSE=0.536, R²=0.387

Phase 3: Foundation Models (2025-2026)
  - Best: {best_foundation['model']}
  - RMSE: {best_foundation['rmse']:.4f}°C
  - R²: {best_foundation['r2']:.4f}
  - Improvement: {improvement:.1f}%

Models Tested:
  - Chronos-2 (Amazon)
  - N-HiTS (Darts)
  - N-BEATS (Darts)
  - TFT (Darts)
  - Foundation Ensemble
"""

axes[1, 1].text(0.5, 0.5, summary_text, 
                ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
axes[1, 1].axis("off")
axes[1, 1].set_title("Evolution Summary")

plt.suptitle("Weather Forecasting: Evolution to State-of-the-Art (2025-2026)", 
             fontsize=16, fontweight="bold", y=0.98)
plt.tight_layout()

fig.savefig(FIGURES_DIR / "foundation_vs_previous_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nSaved: {FIGURES_DIR / 'foundation_vs_previous_comparison.png'}")

print("\n" + "=" * 60)
print("CONCLUSIONS")
print("=" * 60)
print("1. Foundation models represent the state-of-the-art for time series")
print("2. Zero-shot models (Chronos-2) work without training")
print("3. Deep learning models (N-HiTS, N-BEATS, TFT) are mature")
print("4. Ensemble of foundation models provides robust performance")
print(f"5. Best improvement: {improvement:.1f}% RMSE reduction vs previous best")
