"""
Climate analysis module.
Analyzes long-term climate patterns by region and climate zone,
including temperature trends, seasonal/monthly patterns, and precipitation.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path
from loguru import logger

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR
from src.utils.io import load_dataframe

# Consistent color palette for climate zones
ZONE_COLORS = {
    "Tropical": "#FF5722",
    "Subtropical": "#FF9800",
    "Temperate": "#4CAF50",
    "Subarctic": "#2196F3",
    "Polar": "#9C27B0",
}

SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]
FOCUS_ZONES = ["Tropical", "Subtropical", "Temperate", "Subarctic"]


def _ensure_climate_zone(df: pd.DataFrame) -> pd.DataFrame:
    """Add climate_zone column if it is missing from the dataframe."""
    if "climate_zone" not in df.columns:
        from src.data.features import create_climate_zone
        df = create_climate_zone(df)
        logger.info("Climate zones created on-the-fly")
    return df


def _compute_zone_monthly_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly mean temperature and precipitation per climate zone."""
    monthly = (
        df.groupby(["climate_zone", "month"])
        .agg(
            temp_mean=("temperature_celsius", "mean"),
            temp_std=("temperature_celsius", "std"),
            precip_mean=("precip_mm", "mean"),
            precip_std=("precip_mm", "std"),
            count=("temperature_celsius", "count"),
        )
        .reset_index()
    )
    return monthly


def _compute_zone_seasonal_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute seasonal mean temperature and precipitation per climate zone."""
    seasonal = (
        df.groupby(["climate_zone", "season"])
        .agg(
            temp_mean=("temperature_celsius", "mean"),
            temp_std=("temperature_celsius", "std"),
            precip_mean=("precip_mm", "mean"),
            precip_std=("precip_mm", "std"),
            count=("temperature_celsius", "count"),
        )
        .reset_index()
    )
    return seasonal


def _compute_zone_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute overall summary statistics per climate zone."""
    summary = (
        df.groupby("climate_zone")
        .agg(
            temp_mean=("temperature_celsius", "mean"),
            temp_min=("temperature_celsius", "min"),
            temp_max=("temperature_celsius", "max"),
            temp_std=("temperature_celsius", "std"),
            precip_mean=("precip_mm", "mean"),
            precip_total=("precip_mm", "sum"),
            humidity_mean=("humidity", "mean"),
            wind_mean=("wind_kph", "mean"),
            pressure_mean=("pressure_mb", "mean"),
            observation_count=("temperature_celsius", "count"),
        )
        .reset_index()
    )
    return summary


# ---------------------------------------------------------------------------
# Visualization functions
# ---------------------------------------------------------------------------


def plot_temperature_trends_by_zone(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Plot temperature trends over time for each climate zone.

    Shows monthly average temperature per zone with rolling smoothing
    to reveal long-term patterns.
    """
    logger.info("Plotting temperature trends by climate zone")
    df = df.copy()

    # Build a monthly time series per zone
    df["year_month"] = df["datetime_utc"].dt.to_period("M")
    monthly = (
        df.groupby(["climate_zone", "year_month"])["temperature_celsius"]
        .mean()
        .reset_index()
    )
    monthly["year_month_dt"] = monthly["year_month"].dt.to_timestamp()

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # --- Panel 1: raw monthly + 6-month rolling mean per zone ---
    ax = axes[0, 0]
    for zone in FOCUS_ZONES:
        zone_data = monthly[monthly["climate_zone"] == zone].sort_values("year_month_dt")
        if zone_data.empty:
            continue
        color = ZONE_COLORS.get(zone, "gray")
        ax.plot(
            zone_data["year_month_dt"], zone_data["temperature_celsius"],
            alpha=0.25, color=color, linewidth=0.6,
        )
        rolling = zone_data.set_index("year_month_dt")["temperature_celsius"].rolling(6).mean()
        ax.plot(rolling.index, rolling.values, color=color, linewidth=2.2, label=zone)

    ax.set_title("Temperature Trends by Climate Zone (6-month MA)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    # --- Panel 2: box plot of temperature per zone ---
    ax = axes[0, 1]
    zone_order = [z for z in FOCUS_ZONES if z in df["climate_zone"].unique()]
    palette = [ZONE_COLORS.get(z, "gray") for z in zone_order]
    sns.boxplot(
        data=df[df["climate_zone"].isin(zone_order)],
        x="climate_zone", y="temperature_celsius",
        order=zone_order, palette=palette, ax=ax,
    )
    ax.set_title("Temperature Distribution by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Climate Zone")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: monthly profile (all zones overlaid) ---
    ax = axes[1, 0]
    monthly_stats = _compute_zone_monthly_stats(df)
    for zone in FOCUS_ZONES:
        zone_data = monthly_stats[monthly_stats["climate_zone"] == zone].sort_values("month")
        if zone_data.empty:
            continue
        color = ZONE_COLORS.get(zone, "gray")
        ax.plot(zone_data["month"], zone_data["temp_mean"], "o-", color=color,
                linewidth=2, markersize=6, label=zone)
        ax.fill_between(
            zone_data["month"],
            zone_data["temp_mean"] - zone_data["temp_std"],
            zone_data["temp_mean"] + zone_data["temp_std"],
            alpha=0.15, color=color,
        )
    ax.set_title("Monthly Temperature Profile per Zone (mean ± std)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(range(1, 13))
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Panel 4: annual mean temperature bar chart per zone ---
    ax = axes[1, 1]
    annual_mean = df.groupby("climate_zone")["temperature_celsius"].mean()
    annual_mean = annual_mean.reindex(FOCUS_ZONES).dropna()
    bar_colors = [ZONE_COLORS.get(z, "gray") for z in annual_mean.index]
    ax.barh(annual_mean.index, annual_mean.values, color=bar_colors, alpha=0.75, edgecolor="white")
    ax.set_title("Overall Mean Temperature by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Temperature (°C)")
    for i, (val, zone) in enumerate(zip(annual_mean.values, annual_mean.index)):
        ax.text(val + 0.3, i, f"{val:.1f}°C", va="center", fontsize=9)
    ax.grid(True, alpha=0.3, axis="x")

    plt.suptitle("Temperature Trends by Climate Zone", fontsize=16, fontweight="bold", y=0.99)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "climate" / "temperature_trends_by_zone.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


def plot_seasonal_comparison_across_zones(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Compare seasonal temperature and precipitation patterns across climate zones."""
    logger.info("Plotting seasonal comparison across climate zones")

    seasonal = _compute_zone_seasonal_stats(df)
    zone_order = [z for z in FOCUS_ZONES if z in df["climate_zone"].unique()]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --- Panel 1: grouped bar chart — seasonal mean temp per zone ---
    ax = axes[0, 0]
    pivot_temp = seasonal.pivot(index="season", columns="climate_zone", values="temp_mean")
    pivot_temp = pivot_temp.reindex(index=SEASON_ORDER, columns=zone_order)
    pivot_temp.plot(kind="bar", ax=ax, color=[ZONE_COLORS.get(z, "gray") for z in zone_order],
                    edgecolor="white", alpha=0.85)
    ax.set_title("Seasonal Mean Temperature by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(title="Zone", fontsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 2: grouped bar chart — seasonal mean precipitation per zone ---
    ax = axes[0, 1]
    pivot_precip = seasonal.pivot(index="season", columns="climate_zone", values="precip_mean")
    pivot_precip = pivot_precip.reindex(index=SEASON_ORDER, columns=zone_order)
    pivot_precip.plot(kind="bar", ax=ax, color=[ZONE_COLORS.get(z, "gray") for z in zone_order],
                      edgecolor="white", alpha=0.85)
    ax.set_title("Seasonal Mean Precipitation by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Precipitation (mm)")
    ax.legend(title="Zone", fontsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: radar-style line plot — seasonal temp amplitude ---
    ax = axes[1, 0]
    for zone in zone_order:
        zone_data = seasonal[seasonal["climate_zone"] == zone]
        zone_data = zone_data.set_index("season").reindex(SEASON_ORDER)
        color = ZONE_COLORS.get(zone, "gray")
        ax.plot(range(4), zone_data["temp_mean"].values, "o-", color=color,
                linewidth=2, markersize=8, label=zone)
    ax.set_title("Seasonal Temperature Amplitude by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(range(4))
    ax.set_xticklabels(SEASON_ORDER)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Panel 4: seasonal temperature range (max - min) per zone ---
    ax = axes[1, 1]
    temp_range = (
        df[df["climate_zone"].isin(zone_order)]
        .groupby("climate_zone")["temperature_celsius"]
        .agg(lambda x: x.quantile(0.95) - x.quantile(0.05))
        .reindex(zone_order)
    )
    bar_colors = [ZONE_COLORS.get(z, "gray") for z in temp_range.index]
    ax.bar(temp_range.index, temp_range.values, color=bar_colors, alpha=0.75, edgecolor="white")
    ax.set_title("Seasonal Temperature Range (5th–95th pctl) by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Climate Zone")
    ax.set_ylabel("Temperature Range (°C)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Seasonal Comparison Across Climate Zones", fontsize=16, fontweight="bold", y=0.99)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "climate" / "seasonal_comparison_across_zones.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


def plot_precipitation_patterns_by_zone(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Analyze and visualize precipitation patterns per climate zone."""
    logger.info("Plotting precipitation patterns by climate zone")

    zone_order = [z for z in FOCUS_ZONES if z in df["climate_zone"].unique()]
    monthly = _compute_zone_monthly_stats(df)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --- Panel 1: monthly precipitation profile per zone ---
    ax = axes[0, 0]
    for zone in zone_order:
        zone_data = monthly[monthly["climate_zone"] == zone].sort_values("month")
        color = ZONE_COLORS.get(zone, "gray")
        ax.plot(zone_data["month"], zone_data["precip_mean"], "o-", color=color,
                linewidth=2, markersize=6, label=zone)
    ax.set_title("Monthly Precipitation Profile by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Precipitation (mm)")
    ax.set_xticks(range(1, 13))
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Panel 2: precipitation distribution (violin) per zone ---
    ax = axes[0, 1]
    plot_df = df[df["climate_zone"].isin(zone_order)]
    palette = {z: ZONE_COLORS.get(z, "gray") for z in zone_order}
    sns.violinplot(
        data=plot_df, x="climate_zone", y="precip_mm",
        order=zone_order, palette=palette, ax=ax, inner="box",
    )
    ax.set_title("Precipitation Distribution by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Climate Zone")
    ax.set_ylabel("Precipitation (mm)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: frequency of precipitation events per zone ---
    ax = axes[1, 0]
    precip_freq = (
        plot_df.groupby("climate_zone")["precip_mm"]
        .apply(lambda x: (x > 0).sum() / len(x) * 100)
        .reindex(zone_order)
    )
    bar_colors = [ZONE_COLORS.get(z, "gray") for z in precip_freq.index]
    ax.bar(precip_freq.index, precip_freq.values, color=bar_colors, alpha=0.75, edgecolor="white")
    ax.set_title("Frequency of Precipitation Events by Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Climate Zone")
    ax.set_ylabel("% of Observations with Precipitation")
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 4: seasonal precipitation box plots per zone (2x2 faceted) ---
    ax = axes[1, 1]
    sns.boxplot(
        data=plot_df[plot_df["precip_mm"] > 0],
        x="season", y="precip_mm", hue="climate_zone",
        hue_order=zone_order, palette=palette,
        order=SEASON_ORDER, ax=ax, legend=True,
    )
    ax.set_title("Precipitation by Season and Zone (non-zero)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Precipitation (mm)")
    ax.set_yscale("log")
    ax.legend(title="Zone", fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Precipitation Patterns by Climate Zone", fontsize=16, fontweight="bold", y=0.99)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "climate" / "precipitation_patterns_by_zone.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


def plot_climate_zone_statistics_table(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Generate a formatted statistics table summarizing each climate zone."""
    logger.info("Generating climate zone statistics table")

    summary = _compute_zone_summary(df)
    zone_order = [z for z in FOCUS_ZONES if z in summary["climate_zone"].values]
    summary = summary.set_index("climate_zone").reindex(zone_order).reset_index()

    # Build display table with rounded values
    display_cols = {
        "climate_zone": "Zone",
        "temp_mean": "Mean Temp (°C)",
        "temp_min": "Min Temp (°C)",
        "temp_max": "Max Temp (°C)",
        "temp_std": "Temp Std (°C)",
        "precip_mean": "Mean Precip (mm)",
        "humidity_mean": "Mean Humidity (%)",
        "wind_mean": "Mean Wind (kph)",
        "pressure_mean": "Mean Press (mb)",
        "observation_count": "Observations",
    }
    table_df = summary[[c for c in display_cols if c in summary.columns]].copy()
    table_df = table_df.rename(columns=display_cols)

    # Round numeric columns
    numeric_display = [c for c in table_df.columns if c != "Zone"]
    for col in numeric_display:
        table_df[col] = table_df[col].round(1)
    if "Observations" in table_df.columns:
        table_df["Observations"] = table_df["Observations"].apply(lambda x: f"{int(x):,}")

    # Save CSV alongside the figure
    csv_path = FIGURES_DIR / "climate" / "climate_zone_statistics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False)
    logger.info(f"Saved statistics CSV: {csv_path}")

    # Render the table as a matplotlib figure
    fig, ax = plt.subplots(figsize=(18, 4))
    ax.axis("off")
    ax.set_title("Climate Zone Statistics Summary", fontsize=15, fontweight="bold", pad=20)

    cell_text = table_df.values.tolist()
    col_labels = table_df.columns.tolist()

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)

    # Color header row
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#37474F")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Color zone name column with zone colors
    for i, zone in enumerate(zone_order):
        color = ZONE_COLORS.get(zone, "#EEEEEE")
        table[i + 1, 0].set_facecolor(color)
        table[i + 1, 0].set_text_props(fontweight="bold")

    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "climate" / "climate_zone_statistics_table.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_climate_analysis(df: pd.DataFrame = None, save: bool = True) -> dict:
    """Execute the full climate analysis pipeline.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Pre-loaded weather dataframe. If ``None``, loads the cleaned parquet.
    save : bool
        Whether to persist visualizations to disk.

    Returns
    -------
    dict
        Dictionary containing summary statistics, seasonal/monthly data,
        and generated figure objects.
    """
    logger.info("Starting climate analysis pipeline")

    # Load data if not provided
    if df is None:
        df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")

    df = _ensure_climate_zone(df)

    results = {}

    # Compute statistical summaries
    results["zone_summary"] = _compute_zone_summary(df)
    results["monthly_stats"] = _compute_zone_monthly_stats(df)
    results["seasonal_stats"] = _compute_zone_seasonal_stats(df)

    # Generate visualizations
    results["fig_temperature_trends"] = plot_temperature_trends_by_zone(df, save=save)
    results["fig_seasonal_comparison"] = plot_seasonal_comparison_across_zones(df, save=save)
    results["fig_precipitation_patterns"] = plot_precipitation_patterns_by_zone(df, save=save)
    results["fig_zone_statistics_table"] = plot_climate_zone_statistics_table(df, save=save)

    # Log key findings
    summary = results["zone_summary"]
    logger.info("Climate analysis complete. Key findings:")
    for _, row in summary.iterrows():
        logger.info(
            f"  {row['climate_zone']}: mean_temp={row['temp_mean']:.1f}°C, "
            f"mean_precip={row['precip_mean']:.2f}mm, n={int(row['observation_count']):,}"
        )

    return results


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    run_climate_analysis()
