"""
Visualization module for weather data analysis.
Provides consistent styling and reusable plot functions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path
from loguru import logger

from src.config import FIGURES_DIR

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")
sns.set_palette("husl")

COLORS = {
    "primary": "#2196F3",
    "secondary": "#FF9800",
    "danger": "#F44336",
    "success": "#4CAF50",
    "purple": "#9C27B0",
    "teal": "#009688",
}


def setup_plot_style():
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "figure.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def plot_temperature_distribution(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(df["temperature_celsius"].dropna(), bins=50, kde=True,
                 ax=axes[0], color=COLORS["primary"])
    axes[0].set_title("Temperature Distribution (°C)")
    axes[0].set_xlabel("Temperature (°C)")

    sns.boxplot(data=df, x="season", y="temperature_celsius",
                ax=axes[1], palette="husl")
    axes[1].set_title("Temperature by Season")
    axes[1].set_xlabel("Season")
    axes[1].set_ylabel("Temperature (°C)")

    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "temperature_distribution.png", bbox_inches="tight")
        logger.info(f"Saved figure: {FIGURES_DIR / 'temperature_distribution.png'}")
    return fig


def plot_precipitation_patterns(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(df["precip_mm"].dropna(), bins=50, kde=True,
                 ax=axes[0], color=COLORS["teal"])
    axes[0].set_title("Precipitation Distribution (mm)")
    axes[0].set_xlabel("Precipitation (mm)")

    monthly_precip = df.groupby("month")["precip_mm"].mean()
    axes[1].bar(monthly_precip.index, monthly_precip.values, color=COLORS["primary"])
    axes[1].set_title("Average Monthly Precipitation")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Precipitation (mm)")
    axes[1].set_xticks(range(1, 13))

    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "precipitation_patterns.png", bbox_inches="tight")
        logger.info(f"Saved figure: {FIGURES_DIR / 'precipitation_patterns.png'}")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame,
                             columns: list = None,
                             save: bool = True) -> plt.Figure:
    setup_plot_style()

    if columns is None:
        columns = ["temperature_celsius", "humidity", "pressure_mb",
                   "wind_kph", "precip_mm", "cloud", "uv_index",
                   "feels_like_celsius", "visibility_km"]

    available = [c for c in columns if c in df.columns]
    corr = df[available].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap")

    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "correlation_heatmap.png", bbox_inches="tight")
        logger.info(f"Saved figure: {FIGURES_DIR / 'correlation_heatmap.png'}")
    return fig


def plot_time_series(df: pd.DataFrame,
                     target_col: str = "temperature_celsius",
                     location: str = None,
                     save: bool = True) -> plt.Figure:
    setup_plot_style()

    if location:
        plot_df = df[df["location_name"] == location].copy()
        title = f"{target_col.replace('_', ' ').title()} - {location}"
    else:
        plot_df = df.copy()
        title = f"Global Average {target_col.replace('_', ' ').title()}"
        plot_df = plot_df.groupby("datetime_utc")[target_col].mean().reset_index()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(plot_df["datetime_utc"], plot_df[target_col],
            color=COLORS["primary"], alpha=0.7, linewidth=0.5)

    if "datetime_utc" in plot_df.columns:
        rolling = plot_df.set_index("datetime_utc")[target_col].rolling("7D").mean()
        ax.plot(rolling.index, rolling.values, color=COLORS["danger"],
                linewidth=2, label="7-day rolling mean")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(target_col.replace("_", " ").title())
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)

    plt.tight_layout()
    if save:
        safe_name = location or "global"
        fig.savefig(FIGURES_DIR / f"time_series_{safe_name}.png", bbox_inches="tight")
        logger.info(f"Saved figure: {FIGURES_DIR / f'time_series_{safe_name}.png'}")
    return fig


def plot_air_quality_weather_correlation(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    setup_plot_style()

    aq_cols = ["air_quality_PM2.5", "air_quality_PM10", "air_quality_Ozone",
               "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide",
               "air_quality_Carbon_Monoxide"]
    weather_cols = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb"]

    available_aq = [c for c in aq_cols if c in df.columns]
    available_weather = [c for c in weather_cols if c in df.columns]

    all_cols = available_aq + available_weather
    corr = df[all_cols].corr()

    cross_corr = corr.loc[available_aq, available_weather]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(cross_corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax)
    ax.set_title("Air Quality vs Weather Parameters Correlation")
    ax.set_ylabel("Air Quality Metrics")
    ax.set_xlabel("Weather Parameters")

    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "air_quality_correlation.png", bbox_inches="tight")
        logger.info(f"Saved figure: {FIGURES_DIR / 'air_quality_correlation.png'}")
    return fig
