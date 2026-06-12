"""
Comprehensive EDA module for weather data analysis.
Generates all visualizations and statistical summaries.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger
from scipy import stats

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR
from src.utils.io import load_dataframe


def run_full_eda(df: pd.DataFrame = None, save_all: bool = True) -> dict:
    if df is None:
        df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")

    logger.info("Starting comprehensive EDA")

    if "climate_zone" not in df.columns:
        from src.data.features import create_climate_zone
        df = create_climate_zone(df)

    results = {}

    results["summary"] = generate_summary_stats(df)
    results["temp_plots"] = plot_temperature_analysis(df, save=save_all)
    results["precip_plots"] = plot_precipitation_analysis(df, save=save_all)
    results["correlation"] = plot_correlation_analysis(df, save=save_all)
    results["temporal"] = plot_temporal_patterns(df, save=save_all)
    results["wind"] = plot_wind_analysis(df, save=save_all)
    results["humidity"] = plot_humidity_analysis(df, save=save_all)
    results["spatial"] = plot_spatial_distribution(df, save=save_all)
    results["air_quality"] = plot_air_quality_analysis(df, save=save_all)
    results["condition"] = plot_condition_analysis(df, save=save_all)
    results["stationarity"] = test_stationarity(df)

    logger.info("EDA complete. All results stored.")
    return results


def generate_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Generating summary statistics")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    summary = df[numeric_cols].describe().T
    summary["missing"] = df[numeric_cols].isnull().sum()
    summary["missing_pct"] = (df[numeric_cols].isnull().sum() / len(df) * 100).round(2)
    summary["skew"] = df[numeric_cols].skew()
    summary["kurtosis"] = df[numeric_cols].kurtosis()

    summary_path = FIGURES_DIR / "summary_statistics.csv"
    summary.to_csv(summary_path)
    logger.info(f"Summary statistics saved to {summary_path}")

    return summary


def plot_temperature_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating temperature analysis plots")
    plots = {}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    sns.histplot(df["temperature_celsius"].dropna(), bins=60, kde=True,
                 ax=axes[0, 0], color="#2196F3", edgecolor="white")
    axes[0, 0].set_title("Temperature Distribution (°C)", fontsize=14, fontweight="bold")
    axes[0, 0].set_xlabel("Temperature (°C)")
    axes[0, 0].axvline(df["temperature_celsius"].mean(), color="red",
                       linestyle="--", label=f"Mean: {df['temperature_celsius'].mean():.1f}°C")
    axes[0, 0].legend()

    sns.boxplot(data=df, x="season", y="temperature_celsius", ax=axes[0, 1],
                hue="season", palette="husl", order=["Winter", "Spring", "Summer", "Fall"],
                legend=False)
    axes[0, 1].set_title("Temperature by Season", fontsize=14, fontweight="bold")
    axes[0, 1].set_xlabel("Season")
    axes[0, 1].set_ylabel("Temperature (°C)")

    monthly_temp = df.groupby("month")["temperature_celsius"].agg(["mean", "std"]).reset_index()
    axes[1, 0].plot(monthly_temp["month"], monthly_temp["mean"], "o-", color="#FF5722",
                    linewidth=2, markersize=8)
    axes[1, 0].fill_between(monthly_temp["month"],
                            monthly_temp["mean"] - monthly_temp["std"],
                            monthly_temp["mean"] + monthly_temp["std"],
                            alpha=0.3, color="#FF5722")
    axes[1, 0].set_title("Monthly Temperature (Mean ± Std)", fontsize=14, fontweight="bold")
    axes[1, 0].set_xlabel("Month")
    axes[1, 0].set_ylabel("Temperature (°C)")
    axes[1, 0].set_xticks(range(1, 13))
    axes[1, 0].grid(True, alpha=0.3)

    temp_by_zone = df.groupby("climate_zone")["temperature_celsius"].mean().sort_values()
    colors = {"Tropical": "#FF5722", "Subtropical": "#FF9800", "Temperate": "#4CAF50",
              "Subarctic": "#2196F3", "Polar": "#9C27B0"}
    bar_colors = [colors.get(zone, "gray") for zone in temp_by_zone.index]
    axes[1, 1].barh(temp_by_zone.index, temp_by_zone.values, color=bar_colors, alpha=0.7)
    axes[1, 1].set_title("Average Temperature by Climate Zone", fontsize=14, fontweight="bold")
    axes[1, 1].set_xlabel("Temperature (°C)")

    plt.suptitle("Temperature Analysis", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "temperature_analysis.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'temperature_analysis.png'}")
    plots["temperature_analysis"] = fig

    fig2, ax = plt.subplots(figsize=(14, 6))
    df_temp = df.copy()
    df_temp["date"] = pd.to_datetime(df_temp["datetime_utc"]).dt.date
    daily_temp = df_temp.groupby("date")["temperature_celsius"].mean().reset_index()
    daily_temp["date"] = pd.to_datetime(daily_temp["date"])

    ax.plot(daily_temp["date"], daily_temp["temperature_celsius"],
            alpha=0.3, color="#2196F3", linewidth=0.5, label="Daily")

    rolling_7 = daily_temp.set_index("date")["temperature_celsius"].rolling("7D").mean()
    rolling_30 = daily_temp.set_index("date")["temperature_celsius"].rolling("30D").mean()
    ax.plot(rolling_7.index, rolling_7.values, color="#FF5722", linewidth=2, label="7-day MA")
    ax.plot(rolling_30.index, rolling_30.values, color="#4CAF50", linewidth=2, label="30-day MA")

    ax.set_title("Global Temperature Trend (2024-2026)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        fig2.savefig(FIGURES_DIR / "temperature_trend.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'temperature_trend.png'}")
    plots["temperature_trend"] = fig2

    return plots


def plot_precipitation_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating precipitation analysis plots")
    plots = {}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    precip_nonzero = df[df["precip_mm"] > 0]["precip_mm"]
    sns.histplot(precip_nonzero, bins=50, kde=True, ax=axes[0, 0],
                 color="#00BCD4", edgecolor="white")
    axes[0, 0].set_title("Precipitation Distribution (Non-zero)", fontsize=14, fontweight="bold")
    axes[0, 0].set_xlabel("Precipitation (mm)")
    axes[0, 0].set_xscale("log")

    sns.boxplot(data=df[df["precip_mm"] > 0], x="season", y="precip_mm",
                ax=axes[0, 1], palette="husl", order=["Winter", "Spring", "Summer", "Fall"])
    axes[0, 1].set_title("Precipitation by Season", fontsize=14, fontweight="bold")
    axes[0, 1].set_xlabel("Season")
    axes[0, 1].set_ylabel("Precipitation (mm)")
    axes[0, 1].set_yscale("log")

    monthly_precip = df.groupby("month")["precip_mm"].agg(["mean", "sum", "count"]).reset_index()
    axes[1, 0].bar(monthly_precip["month"], monthly_precip["mean"],
                   color="#00BCD4", alpha=0.7, edgecolor="white")
    axes[1, 0].set_title("Average Monthly Precipitation", fontsize=14, fontweight="bold")
    axes[1, 0].set_xlabel("Month")
    axes[1, 0].set_ylabel("Precipitation (mm)")
    axes[1, 0].set_xticks(range(1, 13))
    axes[1, 0].grid(True, alpha=0.3, axis="y")

    rainy_days = df.groupby("month")["precip_mm"].apply(lambda x: (x > 0).sum() / len(x) * 100).reset_index()
    rainy_days.columns = ["month", "pct_rainy"]
    axes[1, 1].plot(rainy_days["month"], rainy_days["pct_rainy"], "o-",
                    color="#FF9800", linewidth=2, markersize=8)
    axes[1, 1].set_title("% of Rainy Days by Month", fontsize=14, fontweight="bold")
    axes[1, 1].set_xlabel("Month")
    axes[1, 1].set_ylabel("% Rainy Days")
    axes[1, 1].set_xticks(range(1, 13))
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Precipitation Analysis", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "precipitation_analysis.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'precipitation_analysis.png'}")
    plots["precipitation_analysis"] = fig

    return plots


def plot_correlation_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating correlation analysis plots")
    plots = {}

    weather_cols = ["temperature_celsius", "feels_like_celsius", "humidity", "cloud",
                    "pressure_mb", "wind_kph", "precip_mm", "uv_index", "visibility_km"]
    available_cols = [c for c in weather_cols if c in df.columns]

    corr_matrix = df[available_cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8},
                linewidths=0.5)
    ax.set_title("Weather Variables Correlation Matrix (Pearson)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "correlation_matrix.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'correlation_matrix.png'}")
    plots["correlation_matrix"] = fig

    fig2, ax2 = plt.subplots(figsize=(12, 10))
    corr_spearman = df[available_cols].corr(method="spearman")
    sns.heatmap(corr_spearman, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, ax=ax2, cbar_kws={"shrink": 0.8},
                linewidths=0.5)
    ax2.set_title("Weather Variables Correlation Matrix (Spearman)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save:
        fig2.savefig(FIGURES_DIR / "correlation_spearman.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'correlation_spearman.png'}")
    plots["correlation_spearman"] = fig2

    fig3, axes = plt.subplots(2, 2, figsize=(14, 12))

    axes[0, 0].scatter(df["temperature_celsius"], df["humidity"],
                       alpha=0.1, s=5, color="#2196F3")
    axes[0, 0].set_xlabel("Temperature (°C)")
    axes[0, 0].set_ylabel("Humidity (%)")
    axes[0, 0].set_title("Temperature vs Humidity")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].scatter(df["temperature_celsius"], df["pressure_mb"],
                       alpha=0.1, s=5, color="#FF5722")
    axes[0, 1].set_xlabel("Temperature (°C)")
    axes[0, 1].set_ylabel("Pressure (mb)")
    axes[0, 1].set_title("Temperature vs Pressure")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].scatter(df["wind_kph"], df["precip_mm"],
                       alpha=0.1, s=5, color="#4CAF50")
    axes[1, 0].set_xlabel("Wind Speed (kph)")
    axes[1, 0].set_ylabel("Precipitation (mm)")
    axes[1, 0].set_title("Wind vs Precipitation")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].scatter(df["temperature_celsius"], df["uv_index"],
                       alpha=0.1, s=5, color="#9C27B0")
    axes[1, 1].set_xlabel("Temperature (°C)")
    axes[1, 1].set_ylabel("UV Index")
    axes[1, 1].set_title("Temperature vs UV Index")
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Key Variable Relationships", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig3.savefig(FIGURES_DIR / "scatter_relationships.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'scatter_relationships.png'}")
    plots["scatter_relationships"] = fig3

    return plots


def plot_temporal_patterns(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating temporal pattern plots")
    plots = {}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    hourly_pattern = df.groupby("hour")["temperature_celsius"].mean()
    axes[0, 0].plot(hourly_pattern.index, hourly_pattern.values, "o-",
                    color="#FF5722", linewidth=2, markersize=8)
    axes[0, 0].set_title("Average Temperature by Hour of Day", fontsize=14, fontweight="bold")
    axes[0, 0].set_xlabel("Hour (UTC)")
    axes[0, 0].set_ylabel("Temperature (°C)")
    axes[0, 0].grid(True, alpha=0.3)

    dow_pattern = df.groupby("dayofweek")["temperature_celsius"].mean()
    axes[0, 1].bar(dow_pattern.index, dow_pattern.values, color="#2196F3", alpha=0.7)
    axes[0, 1].set_title("Average Temperature by Day of Week", fontsize=14, fontweight="bold")
    axes[0, 1].set_xlabel("Day of Week (0=Monday)")
    axes[0, 1].set_ylabel("Temperature (°C)")
    axes[0, 1].grid(True, alpha=0.3, axis="y")

    df_copy = df.copy()
    df_copy["year_month"] = df_copy["datetime_utc"].dt.to_period("M")
    monthly_avg = df_copy.groupby("year_month")["temperature_celsius"].mean()
    axes[1, 0].plot(range(len(monthly_avg)), monthly_avg.values, "o-",
                    color="#4CAF50", linewidth=2, markersize=6)
    axes[1, 0].set_title("Monthly Average Temperature", fontsize=14, fontweight="bold")
    axes[1, 0].set_xlabel("Month")
    axes[1, 0].set_ylabel("Temperature (°C)")
    axes[1, 0].set_xticks(range(0, len(monthly_avg), 3))
    axes[1, 0].set_xticklabels([str(x) for x in monthly_avg.index[::3]], rotation=45)
    axes[1, 0].grid(True, alpha=0.3)

    season_order = ["Winter", "Spring", "Summer", "Fall"]
    season_data = [df[df["season"] == s]["temperature_celsius"].values for s in season_order]
    axes[1, 1].violinplot(season_data, showmeans=True, showmedians=True)
    axes[1, 1].set_title("Temperature Distribution by Season", fontsize=14, fontweight="bold")
    axes[1, 1].set_xlabel("Season")
    axes[1, 1].set_ylabel("Temperature (°C)")
    axes[1, 1].set_xticks([1, 2, 3, 4])
    axes[1, 1].set_xticklabels(season_order)
    axes[1, 1].grid(True, alpha=0.3, axis="y")

    plt.suptitle("Temporal Patterns", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "temporal_patterns.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'temporal_patterns.png'}")
    plots["temporal_patterns"] = fig

    return plots


def plot_wind_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating wind analysis plots")
    plots = {}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    sns.histplot(df["wind_kph"].dropna(), bins=50, kde=True,
                 ax=axes[0, 0], color="#00BCD4", edgecolor="white")
    axes[0, 0].set_title("Wind Speed Distribution", fontsize=14, fontweight="bold")
    axes[0, 0].set_xlabel("Wind Speed (kph)")

    wind_dir_counts = df["wind_direction"].value_counts().head(8)
    axes[0, 1].barh(wind_dir_counts.index, wind_dir_counts.values,
                    color="#FF9800", alpha=0.7)
    axes[0, 1].set_title("Wind Direction Frequency (Top 8)", fontsize=14, fontweight="bold")
    axes[0, 1].set_xlabel("Count")

    sns.boxplot(data=df, x="season", y="wind_kph", ax=axes[1, 0],
                palette="husl", order=["Winter", "Spring", "Summer", "Fall"])
    axes[1, 0].set_title("Wind Speed by Season", fontsize=14, fontweight="bold")
    axes[1, 0].set_xlabel("Season")
    axes[1, 0].set_ylabel("Wind Speed (kph)")

    axes[1, 1].scatter(df["wind_kph"], df["gust_kph"],
                       alpha=0.1, s=5, color="#9C27B0")
    axes[1, 1].set_xlabel("Wind Speed (kph)")
    axes[1, 1].set_ylabel("Gust Speed (kph)")
    axes[1, 1].set_title("Wind Speed vs Gust Speed")
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Wind Analysis", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "wind_analysis.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'wind_analysis.png'}")
    plots["wind_analysis"] = fig

    return plots


def plot_humidity_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating humidity analysis plots")
    plots = {}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    sns.histplot(df["humidity"].dropna(), bins=50, kde=True,
                 ax=axes[0, 0], color="#4CAF50", edgecolor="white")
    axes[0, 0].set_title("Humidity Distribution", fontsize=14, fontweight="bold")
    axes[0, 0].set_xlabel("Humidity (%)")

    sns.boxplot(data=df, x="season", y="humidity", ax=axes[0, 1],
                palette="husl", order=["Winter", "Spring", "Summer", "Fall"])
    axes[0, 1].set_title("Humidity by Season", fontsize=14, fontweight="bold")
    axes[0, 1].set_xlabel("Season")
    axes[0, 1].set_ylabel("Humidity (%)")

    monthly_humidity = df.groupby("month")["humidity"].mean()
    axes[1, 0].plot(monthly_humidity.index, monthly_humidity.values, "o-",
                    color="#2196F3", linewidth=2, markersize=8)
    axes[1, 0].set_title("Average Monthly Humidity", fontsize=14, fontweight="bold")
    axes[1, 0].set_xlabel("Month")
    axes[1, 0].set_ylabel("Humidity (%)")
    axes[1, 0].set_xticks(range(1, 13))
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].scatter(df["temperature_celsius"], df["humidity"],
                       alpha=0.1, s=5, color="#FF5722")
    axes[1, 1].set_xlabel("Temperature (°C)")
    axes[1, 1].set_ylabel("Humidity (%)")
    axes[1, 1].set_title("Temperature vs Humidity")
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Humidity Analysis", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "humidity_analysis.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'humidity_analysis.png'}")
    plots["humidity_analysis"] = fig

    return plots


def plot_spatial_distribution(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating spatial distribution plots")
    plots = {}

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    location_stats = df.groupby(["latitude", "longitude"])["temperature_celsius"].mean().reset_index()
    scatter = axes[0, 0].scatter(location_stats["longitude"], location_stats["latitude"],
                                 c=location_stats["temperature_celsius"], cmap="RdYlBu_r",
                                 s=10, alpha=0.7, edgecolors="none")
    cbar = plt.colorbar(scatter, ax=axes[0, 0], shrink=0.8)
    cbar.set_label("Temperature (°C)")
    axes[0, 0].set_title("Global Temperature Distribution", fontsize=14, fontweight="bold")
    axes[0, 0].set_xlabel("Longitude")
    axes[0, 0].set_ylabel("Latitude")
    axes[0, 0].set_xlim(-180, 180)
    axes[0, 0].set_ylim(-90, 90)
    axes[0, 0].grid(True, alpha=0.3)

    country_temp = df.groupby("country")["temperature_celsius"].mean().sort_values(ascending=False)
    top_15 = country_temp.head(15)
    axes[0, 1].barh(top_15.index, top_15.values, color="#FF5722", alpha=0.7)
    axes[0, 1].set_title("Top 15 Hottest Countries", fontsize=14, fontweight="bold")
    axes[0, 1].set_xlabel("Average Temperature (°C)")

    country_precip = df.groupby("country")["precip_mm"].mean().sort_values(ascending=False)
    top_15_precip = country_precip.head(15)
    axes[1, 0].barh(top_15_precip.index, top_15_precip.values, color="#00BCD4", alpha=0.7)
    axes[1, 0].set_title("Top 15 Wettest Countries", fontsize=14, fontweight="bold")
    axes[1, 0].set_xlabel("Average Precipitation (mm)")

    location_humidity = df.groupby(["latitude", "longitude"])["humidity"].mean().reset_index()
    scatter2 = axes[1, 1].scatter(location_humidity["longitude"], location_humidity["latitude"],
                                  c=location_humidity["humidity"], cmap="YlGnBu",
                                  s=10, alpha=0.7, edgecolors="none")
    cbar2 = plt.colorbar(scatter2, ax=axes[1, 1], shrink=0.8)
    cbar2.set_label("Humidity (%)")
    axes[1, 1].set_title("Global Humidity Distribution", fontsize=14, fontweight="bold")
    axes[1, 1].set_xlabel("Longitude")
    axes[1, 1].set_ylabel("Latitude")
    axes[1, 1].set_xlim(-180, 180)
    axes[1, 1].set_ylim(-90, 90)
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle("Spatial Distribution Analysis", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "spatial_distribution.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'spatial_distribution.png'}")
    plots["spatial_distribution"] = fig

    return plots


def plot_air_quality_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating air quality analysis plots")
    plots = {}

    aq_cols = ["air_quality_PM2.5", "air_quality_PM10", "air_quality_Ozone",
               "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide",
               "air_quality_Carbon_Monoxide"]
    available_aq = [c for c in aq_cols if c in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes_flat = axes.flatten()

    for i, col in enumerate(available_aq[:6]):
        sns.histplot(df[col].dropna(), bins=50, kde=True, ax=axes_flat[i],
                     color="#9C27B0", edgecolor="white")
        axes_flat[i].set_title(col.replace("air_quality_", "").replace("_", " "),
                               fontsize=12, fontweight="bold")
        axes_flat[i].set_xlabel("Concentration")
        if i > 0:
            axes_flat[i].set_xscale("log")

    plt.suptitle("Air Quality Pollutants Distribution", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "air_quality_distribution.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'air_quality_distribution.png'}")
    plots["air_quality_distribution"] = fig

    weather_cols = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb"]
    available_weather = [c for c in weather_cols if c in df.columns]
    all_cols = available_aq + available_weather
    corr = df[all_cols].corr()

    fig2, ax = plt.subplots(figsize=(12, 10))
    aq_weather_corr = corr.loc[available_aq, available_weather]
    sns.heatmap(aq_weather_corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Air Quality vs Weather Parameters Correlation", fontsize=14, fontweight="bold")
    ax.set_ylabel("Air Quality Metrics")
    ax.set_xlabel("Weather Parameters")
    plt.tight_layout()

    if save:
        fig2.savefig(FIGURES_DIR / "air_quality_weather_correlation.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'air_quality_weather_correlation.png'}")
    plots["air_quality_weather_correlation"] = fig2

    return plots


def plot_condition_analysis(df: pd.DataFrame, save: bool = True) -> dict:
    logger.info("Creating weather condition analysis plots")
    plots = {}

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    condition_counts = df["condition_text"].value_counts().head(15)
    axes[0].barh(condition_counts.index, condition_counts.values,
                 color="#2196F3", alpha=0.7)
    axes[0].set_title("Top 15 Weather Conditions", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Count")
    axes[0].invert_yaxis()

    condition_temp = df.groupby("condition_text")["temperature_celsius"].mean().sort_values(ascending=False)
    top_10_temp = condition_temp.head(10)
    axes[1].barh(top_10_temp.index, top_10_temp.values, color="#FF5722", alpha=0.7)
    axes[1].set_title("Average Temperature by Weather Condition (Top 10)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Temperature (°C)")
    axes[1].invert_yaxis()

    plt.suptitle("Weather Conditions Analysis", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        fig.savefig(FIGURES_DIR / "condition_analysis.png", dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {FIGURES_DIR / 'condition_analysis.png'}")
    plots["condition_analysis"] = fig

    return plots


def test_stationarity(df: pd.DataFrame) -> dict:
    logger.info("Testing stationarity of key time series")
    from statsmodels.tsa.stattools import adfuller, kpss

    results = {}

    df_daily = df.copy()
    df_daily["date"] = pd.to_datetime(df_daily["datetime_utc"]).dt.date
    daily_temp = df_daily.groupby("date")["temperature_celsius"].mean().reset_index()
    daily_temp = daily_temp.sort_values("date")
    series = daily_temp["temperature_celsius"].values

    adf_result = adfuller(series, autolag="AIC")
    kpss_result = kpss(series, regression="ct", nlags="auto")

    results["temperature"] = {
        "adf_stat": adf_result[0],
        "adf_pvalue": adf_result[1],
        "adf_lags": adf_result[2],
        "adf_critical": adf_result[4],
        "kpss_stat": kpss_result[0],
        "kpss_pvalue": kpss_result[1],
        "kpss_lags": kpss_result[2],
        "kpss_critical": kpss_result[3],
        "is_stationary_adf": adf_result[1] < 0.05,
        "is_stationary_kpss": kpss_result[1] > 0.05,
    }

    logger.info(f"Temperature stationarity test:")
    logger.info(f"  ADF: stat={adf_result[0]:.4f}, p={adf_result[1]:.4f}, "
                f"stationary={adf_result[1] < 0.05}")
    logger.info(f"  KPSS: stat={kpss_result[0]:.4f}, p={kpss_result[1]:.4f}, "
                f"stationary={kpss_result[1] > 0.05}")

    return results


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    run_full_eda()
