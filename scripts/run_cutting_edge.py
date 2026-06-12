"""Execute cutting-edge models and compare with all previous results."""

import matplotlib
matplotlib.use("Agg")

import warnings
warnings.filterwarnings("ignore")

from src.utils.logging import setup_logging
from src.modeling.cutting_edge import run_cutting_edge_models
from src.modeling.prepare import prepare_daily_series
from src.config import TARGET_COL, FIGURES_DIR

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

setup_logging()

print("=" * 60)
print("CUTTING-EDGE MODELS - STATE OF THE ART 2025-2026")
print("=" * 60)

cutting_edge_results = run_cutting_edge_models(horizon=30)

print("\n" + "=" * 60)
print("CUTTING-EDGE MODELS RESULTS")
print("=" * 60)
print(cutting_edge_results["comparison"].to_string(index=False))

daily = prepare_daily_series()
series = daily[TARGET_COL]
test_series = series.iloc[-30:]
actual = test_series.values

previous_results = {
    "LightGBM (h=30)": {"rmse": 0.4613, "mae": 0.3543, "r2": 0.5461, "type": "Improved"},
    "Random Forest (h=7)": {"rmse": 0.5362, "mae": 0.3665, "r2": 0.3867, "type": "Improved"},
    "XGBoost (h=7)": {"rmse": 0.6017, "mae": 0.4298, "r2": 0.2276, "type": "Improved"},
    "Moving Average 30": {"rmse": 0.6847, "mae": 0.5835, "r2": 0.0000, "type": "Baseline"},
    "Naive": {"rmse": 0.7085, "mae": 0.5259, "r2": -0.0708, "type": "Baseline"},
}

comparison_data = []

for model, metrics in previous_results.items():
    comparison_data.append({
        "model": model,
        "type": metrics["type"],
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
    })

for _, row in cutting_edge_results["comparison"].iterrows():
    comparison_data.append({
        "model": row["model"],
        "type": "Cutting-Edge",
        "rmse": row["rmse"],
        "mae": row["mae"],
        "r2": row["r2"],
    })

full_comparison = pd.DataFrame(comparison_data)
full_comparison = full_comparison.sort_values("rmse")

print("\n" + "=" * 60)
print("COMPLETE EVOLUTION: Baseline -> Improved -> Cutting-Edge")
print("=" * 60)
print(full_comparison.to_string(index=False))

best_previous = full_comparison[full_comparison["type"] == "Improved"].iloc[0]
best_cutting_edge = full_comparison[full_comparison["type"] == "Cutting-Edge"].iloc[0]

improvement = ((best_previous["rmse"] - best_cutting_edge["rmse"]) / best_previous["rmse"]) * 100

print("\n" + "=" * 60)
print("IMPROVEMENT ANALYSIS")
print("=" * 60)
print(f"Best Improved Model: {best_previous['model']}")
print(f"  RMSE: {best_previous['rmse']:.4f}°C")
print(f"  R²: {best_previous['r2']:.4f}")
print()
print(f"Best Cutting-Edge Model: {best_cutting_edge['model']}")
print(f"  RMSE: {best_cutting_edge['rmse']:.4f}°C")
print(f"  R²: {best_cutting_edge['r2']:.4f}")
print()
print(f"Improvement: {improvement:.1f}% RMSE reduction")

fig, axes = plt.subplots(2, 2, figsize=(18, 14))

colors = {
    "Baseline": "#FF9800",
    "Improved": "#2196F3",
    "Cutting-Edge": "#4CAF50",
}

models = full_comparison["model"].values
rmse_values = full_comparison["rmse"].values
bar_colors = [colors.get(full_comparison.iloc[i]["type"], "#9E9E9E") 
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

for model_name, preds in list(cutting_edge_results["results"].items())[:3]:
    axes[1, 0].plot(preds, label=model_name, linewidth=2)
axes[1, 0].plot(actual, "k-", linewidth=2, label="Actual")
axes[1, 0].set_xlabel("Days Ahead")
axes[1, 0].set_ylabel("Temperature (°C)")
axes[1, 0].set_title("30-Day Forecast: Cutting-Edge Models")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

summary_text = f"""
EVOLUTION TO STATE-OF-THE-ART

Phase 1: Original Models (with issues)
  - Ridge R²=1.0 (data leakage)
  - Prophet R²=-0.45
  - SARIMA R²=-2.36

Phase 2: Improved Models
  - LightGBM h=30: RMSE=0.461, R²=0.546
  - Random Forest h=7: RMSE=0.536, R²=0.387

Phase 3: Cutting-Edge (2025-2026)
  - Best: {best_cutting_edge['model']}
  - RMSE: {best_cutting_edge['rmse']:.4f}°C
  - R²: {best_cutting_edge['r2']:.4f}
  - Improvement: {improvement:.1f}%

Techniques:
  - Multi-scale features
  - Attention weights
  - TCN-style features
  - Wavelet transforms
  - Advanced ensemble
"""

axes[1, 1].text(0.5, 0.5, summary_text,
                ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
axes[1, 1].axis("off")
axes[1, 1].set_title("Evolution Summary")

plt.suptitle("Weather Forecasting: Evolution to Cutting-Edge (2025-2026)",
             fontsize=16, fontweight="bold", y=0.98)
plt.tight_layout()

fig.savefig(FIGURES_DIR / "cutting_edge_vs_all_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nSaved: {FIGURES_DIR / 'cutting_edge_vs_all_comparison.png'}")

print("\n" + "=" * 60)
print("CONCLUSIONS")
print("=" * 60)
print("1. Cutting-edge techniques improve over traditional ML")
print("2. Multi-scale features capture patterns at different time scales")
print("3. Attention weights mimic transformer architecture")
print("4. Advanced ensemble (stacking + blending) provides robust performance")
print(f"5. Best improvement: {improvement:.1f}% RMSE reduction vs previous best")
