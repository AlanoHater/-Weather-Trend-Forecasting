"""Execute basic forecasting models and generate comparison."""

import matplotlib
matplotlib.use("Agg")

from src.utils.logging import setup_logging
from src.modeling.basic_models import run_all_basic_models
import matplotlib.pyplot as plt
import numpy as np
from src.config import FIGURES_DIR

setup_logging()

print("=" * 60)
print("FASE 4: BASIC FORECASTING MODELS")
print("=" * 60)

results = run_all_basic_models(test_days=30)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results["comparison"].to_string())

daily = results["daily"]
model_results = results["results"]

fig, axes = plt.subplots(len(model_results), 1, figsize=(16, 6 * len(model_results)))
if len(model_results) == 1:
    axes = [axes]

for idx, (name, result) in enumerate(model_results.items()):
    ax = axes[idx]
    dates = daily["date"].values[-60:]
    actual_history = daily["temperature_celsius"].values[-60:-30]

    ax.plot(dates[:30], actual_history, "b-", linewidth=1.5, label="Train (last 30d)")
    test_dates = daily["date"].values[-30:]
    ax.plot(test_dates, result["actual"], "k-", linewidth=2, label="Actual")
    ax.plot(test_dates, result["predictions"], "r--", linewidth=2, label=result["model_name"])

    if "conf_int_lower" in result:
        ax.fill_between(test_dates, result["conf_int_lower"], result["conf_int_upper"],
                        alpha=0.2, color="red", label="95% CI")

    m = result["metrics"]
    ax.set_title(f"{result['model_name']} | RMSE={m['rmse']:.2f}°C, MAE={m['mae']:.2f}°C, "
                 f"MAPE={m['mape']:.1f}%, R²={m['r2']:.4f}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

plt.suptitle("Basic Model Forecasting Comparison (30-day ahead)",
             fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "basic_models_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nSaved: {FIGURES_DIR / 'basic_models_comparison.png'}")

fig2, ax2 = plt.subplots(figsize=(12, 6))
model_names = list(model_results.keys())
rmse_values = [model_results[n]["metrics"]["rmse"] for n in model_names]
mae_values = [model_results[n]["metrics"]["mae"] for n in model_names]
r2_values = [model_results[n]["metrics"]["r2"] for n in model_names]

x = np.arange(len(model_names))
width = 0.25
bars1 = ax2.bar(x - width, rmse_values, width, label="RMSE", color="#F44336", alpha=0.7)
bars2 = ax2.bar(x, mae_values, width, label="MAE", color="#FF9800", alpha=0.7)
bars3 = ax2.bar(x + width, r2_values, width, label="R²", color="#4CAF50", alpha=0.7)

ax2.set_xlabel("Model")
ax2.set_ylabel("Score")
ax2.set_title("Model Performance Metrics Comparison", fontsize=14, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(model_names)
ax2.legend()
ax2.grid(True, alpha=0.3, axis="y")

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
fig2.savefig(FIGURES_DIR / "basic_models_metrics.png", dpi=150, bbox_inches="tight")
print(f"Saved: {FIGURES_DIR / 'basic_models_metrics.png'}")

best_model = results["comparison"].index[0]
best_metrics = results["comparison"].iloc[0]
print(f"\nBest model: {best_model}")
print(f"  RMSE: {best_metrics['rmse']:.4f}°C")
print(f"  MAE:  {best_metrics['mae']:.4f}°C")
print(f"  MAPE: {best_metrics['mape']:.2f}%")
print(f"  R²:   {best_metrics['r2']:.4f}")
