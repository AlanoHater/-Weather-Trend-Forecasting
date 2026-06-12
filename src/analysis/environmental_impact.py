"""
Environmental impact analysis module.
Analyzes air quality correlations with weather parameters,
creates composite indices, and studies pollution patterns by zone and season.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR
from src.utils.io import load_dataframe

# Air quality pollutant columns mapping (internal name -> short label)
AQ_COLUMNS = {
    "air_quality_PM2.5": "PM2.5",
    "air_quality_PM10": "PM10",
    "air_quality_Ozone": "O3",
    "air_quality_Nitrogen_dioxide": "NO2",
    "air_quality_Sulphur_dioxide": "SO2",
    "air_quality_Carbon_Monoxide": "CO",
}

# Weather parameter columns used for correlation analysis
WEATHER_COLUMNS = {
    "temperature_celsius": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "wind_kph": "Wind (kph)",
    "pressure_mb": "Pressure (mb)",
}

# Zone color palette (consistent with climate_analysis module)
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


def _get_available_aq_cols(df: pd.DataFrame) -> list:
    """Return list of air quality columns present in the dataframe."""
    return [c for c in AQ_COLUMNS if c in df.columns]


def _get_available_weather_cols(df: pd.DataFrame) -> list:
    """Return list of weather columns present in the dataframe."""
    return [c for c in WEATHER_COLUMNS if c in df.columns]


def create_composite_aqi(df: pd.DataFrame) -> pd.DataFrame:
    """Create a composite air quality index from available pollutant columns.

    Uses weighted average: PM2.5 (35%), PM10 (25%), O3 (15%),
    NO2 (15%), SO2 (5%), CO (5%). Missing values are filled with 0.
    """
    logger.info("Creating composite air quality index")
    df = df.copy()

    weights = {
        "air_quality_PM2.5": 0.35,
        "air_quality_PM10": 0.25,
        "air_quality_Ozone": 0.15,
        "air_quality_Nitrogen_dioxide": 0.15,
        "air_quality_Sulphur_dioxide": 0.05,
        "air_quality_Carbon_Monoxide": 0.05,
    }

    # Only use columns that exist in the dataframe
    available_weights = {k: v for k, v in weights.items() if k in df.columns}

    if not available_weights:
        logger.warning("No air quality columns found; cannot create composite AQI")
        df["aqi_composite_extended"] = np.nan
        return df

    # Re-normalize weights to sum to 1.0 based on available columns
    total_weight = sum(available_weights.values())
    normalized_weights = {k: v / total_weight for k, v in available_weights.items()}

    df["aqi_composite_extended"] = sum(
        df[col].fillna(0) * w for col, w in normalized_weights.items()
    )

    logger.info(
        f"Composite AQI created from {len(normalized_weights)} pollutants "
        f"(weights: {', '.join(f'{AQ_COLUMNS[k]}={v:.2f}' for k, v in normalized_weights.items())})"
    )
    return df


def compute_aq_weather_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation between air quality pollutants and weather parameters."""
    aq_cols = _get_available_aq_cols(df)
    weather_cols = _get_available_weather_cols(df)

    if not aq_cols or not weather_cols:
        logger.warning("Insufficient columns for correlation computation")
        return pd.DataFrame()

    all_cols = aq_cols + weather_cols
    corr_matrix = df[all_cols].corr(method="pearson")

    # Extract cross-correlation block (AQ vs weather)
    cross_corr = corr_matrix.loc[aq_cols, weather_cols]
    logger.info(f"Computed AQ-weather correlation matrix: {cross_corr.shape}")
    return cross_corr


def compute_aq_full_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute full correlation matrix among all AQ and weather columns."""
    aq_cols = _get_available_aq_cols(df)
    weather_cols = _get_available_weather_cols(df)
    all_cols = aq_cols + weather_cols

    if not all_cols:
        return pd.DataFrame()

    return df[all_cols].corr(method="pearson")


def compute_aq_by_zone(df: pd.DataFrame) -> pd.DataFrame:
    """Compute air quality statistics grouped by climate zone."""
    aq_cols = _get_available_aq_cols(df)
    if not aq_cols:
        return pd.DataFrame()

    # Include composite index if available
    if "aqi_composite_extended" in df.columns:
        aq_cols = aq_cols + ["aqi_composite_extended"]

    zone_aq = (
        df.groupby("climate_zone")[aq_cols]
        .agg(["mean", "std", "median", "min", "max"])
    )
    logger.info(f"Computed AQ statistics by zone for {len(aq_cols)} pollutants")
    return zone_aq


def compute_aq_by_season(df: pd.DataFrame) -> pd.DataFrame:
    """Compute air quality statistics grouped by season."""
    aq_cols = _get_available_aq_cols(df)
    if "aqi_composite_extended" in df.columns:
        aq_cols = aq_cols + ["aqi_composite_extended"]

    if not aq_cols:
        return pd.DataFrame()

    season_aq = (
        df.groupby("season")[aq_cols]
        .agg(["mean", "std", "median"])
    )
    logger.info("Computed AQ statistics by season")
    return season_aq


# ---------------------------------------------------------------------------
# Visualization functions
# ---------------------------------------------------------------------------


def plot_aq_weather_scatter(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Generate scatter plots of air quality pollutants vs key weather parameters.

    Creates a grid with PM2.5, PM10, O3, NO2 on rows and
    temperature, humidity, wind, pressure on columns.
    """
    logger.info("Plotting air quality vs weather scatter plots")

    aq_cols = _get_available_aq_cols(df)[:4]  # Top 4 pollutants
    weather_cols = _get_available_weather_cols(df)

    if not aq_cols or not weather_cols:
        logger.warning("Not enough columns for scatter plots")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", fontsize=14)
        return fig

    n_rows = len(aq_cols)
    n_cols = len(weather_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

    # Ensure axes is 2D even if one dimension is 1
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes[np.newaxis, :]
    elif n_cols == 1:
        axes = axes[:, np.newaxis]

    # Sample data for performance (scatter with many points is slow)
    sample_size = min(10000, len(df))
    plot_df = df.sample(n=sample_size, random_state=42)

    scatter_cmap = plt.cm.viridis

    for i, aq_col in enumerate(aq_cols):
        for j, w_col in enumerate(weather_cols):
            ax = axes[i, j]
            # Color by climate zone if available
            if "climate_zone" in plot_df.columns:
                for zone in FOCUS_ZONES:
                    mask = plot_df["climate_zone"] == zone
                    if mask.sum() == 0:
                        continue
                    ax.scatter(
                        plot_df.loc[mask, w_col], plot_df.loc[mask, aq_col],
                        alpha=0.15, s=4, color=ZONE_COLORS.get(zone, "gray"),
                        label=zone if i == 0 and j == 0 else None,
                    )
            else:
                ax.scatter(
                    plot_df[w_col], plot_df[aq_col],
                    alpha=0.15, s=4, color="#2196F3",
                )

            ax.set_xlabel(WEATHER_COLUMNS.get(w_col, w_col), fontsize=9)
            ax.set_ylabel(AQ_COLUMNS.get(aq_col, aq_col), fontsize=9)
            ax.grid(True, alpha=0.2)

            # Add correlation coefficient as text
            valid = df[[aq_col, w_col]].dropna()
            if len(valid) > 10:
                r = valid[aq_col].corr(valid[w_col])
                ax.text(
                    0.05, 0.95, f"r={r:.3f}", transform=ax.transAxes,
                    fontsize=9, verticalalignment="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7),
                )

    # Add legend from first subplot
    if "climate_zone" in plot_df.columns:
        axes[0, 0].legend(fontsize=7, loc="upper right", markerscale=3)

    plt.suptitle("Air Quality vs Weather Parameters", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "environmental" / "aq_weather_scatter.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


def plot_aq_correlation_heatmap(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Plot correlation heatmap between all air quality and weather variables."""
    logger.info("Plotting air quality correlation heatmap")

    full_corr = compute_aq_full_correlations(df)
    if full_corr.empty:
        logger.warning("No data for heatmap")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", fontsize=14)
        return fig

    # Rename columns to short labels for readability
    rename_map = {**AQ_COLUMNS, **WEATHER_COLUMNS}
    renamed_corr = full_corr.rename(index=rename_map, columns=rename_map)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # --- Panel 1: full correlation heatmap ---
    mask = np.triu(np.ones_like(renamed_corr, dtype=bool))
    sns.heatmap(
        renamed_corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, square=True, ax=axes[0],
        cbar_kws={"shrink": 0.8}, linewidths=0.5,
    )
    axes[0].set_title("Full AQ–Weather Correlation Matrix", fontsize=13, fontweight="bold")

    # --- Panel 2: cross-correlation only (AQ rows x weather columns) ---
    cross_corr = compute_aq_weather_correlations(df)
    if not cross_corr.empty:
        cross_renamed = cross_corr.rename(index=rename_map, columns=rename_map)
        sns.heatmap(
            cross_renamed, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, square=True, ax=axes[1],
            cbar_kws={"shrink": 0.8}, linewidths=0.5,
        )
        axes[1].set_title("AQ Pollutants vs Weather (Cross-Correlation)", fontsize=13, fontweight="bold")
        axes[1].set_ylabel("Air Quality Pollutants")
        axes[1].set_xlabel("Weather Parameters")

    plt.suptitle("Air Quality Correlation Analysis", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "environmental" / "aq_correlation_heatmap.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


def plot_aq_by_season_zone(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Visualize air quality patterns broken down by season and climate zone."""
    logger.info("Plotting air quality by season and climate zone")

    # Ensure composite AQI exists
    if "aqi_composite_extended" not in df.columns:
        df = create_composite_aqi(df)

    zone_order = [z for z in FOCUS_ZONES if z in df["climate_zone"].unique()]
    plot_df = df[df["climate_zone"].isin(zone_order)].copy()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --- Panel 1: composite AQI by season (box plot, faceted by zone via hue) ---
    ax = axes[0, 0]
    palette = {z: ZONE_COLORS.get(z, "gray") for z in zone_order}
    sns.boxplot(
        data=plot_df, x="season", y="aqi_composite_extended",
        hue="climate_zone", hue_order=zone_order, palette=palette,
        order=SEASON_ORDER, ax=ax,
    )
    ax.set_title("Composite AQI by Season and Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Composite AQI")
    ax.legend(title="Zone", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 2: mean AQI per zone per season (line plot) ---
    ax = axes[0, 1]
    season_zone = (
        plot_df.groupby(["climate_zone", "season"])["aqi_composite_extended"]
        .mean()
        .reset_index()
    )
    for zone in zone_order:
        zone_data = season_zone[season_zone["climate_zone"] == zone]
        zone_data = zone_data.set_index("season").reindex(SEASON_ORDER)
        color = ZONE_COLORS.get(zone, "gray")
        ax.plot(range(4), zone_data["aqi_composite_extended"].values, "o-",
                color=color, linewidth=2, markersize=8, label=zone)
    ax.set_title("Mean Composite AQI Seasonal Pattern", fontsize=13, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Composite AQI")
    ax.set_xticks(range(4))
    ax.set_xticklabels(SEASON_ORDER)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: PM2.5 distribution by zone (violin) ---
    ax = axes[1, 0]
    if "air_quality_PM2.5" in plot_df.columns:
        sns.violinplot(
            data=plot_df, x="climate_zone", y="air_quality_PM2.5",
            order=zone_order, palette=palette, ax=ax, inner="box",
        )
        ax.set_title("PM2.5 Distribution by Climate Zone", fontsize=13, fontweight="bold")
        ax.set_xlabel("Climate Zone")
        ax.set_ylabel("PM2.5 Concentration")
        ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 4: PM10 distribution by season ---
    ax = axes[1, 1]
    if "air_quality_PM10" in plot_df.columns:
        sns.boxplot(
            data=plot_df, x="season", y="air_quality_PM10",
            order=SEASON_ORDER, palette="husl", ax=ax,
        )
        ax.set_title("PM10 Distribution by Season", fontsize=13, fontweight="bold")
        ax.set_xlabel("Season")
        ax.set_ylabel("PM10 Concentration")
        ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Air Quality by Season and Climate Zone", fontsize=16, fontweight="bold", y=0.99)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "environmental" / "aq_by_season_zone.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


def plot_pollution_patterns(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Analyze and visualize detailed pollution patterns across zones.

    Includes pollutant profiles, pollution roses, and temporal patterns.
    """
    logger.info("Plotting pollution patterns")

    aq_cols = _get_available_aq_cols(df)
    zone_order = [z for z in FOCUS_ZONES if z in df["climate_zone"].unique()]

    if not aq_cols:
        logger.warning("No air quality columns available for pollution patterns")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No AQ data", ha="center", va="center", fontsize=14)
        return fig

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # --- Panel 1: mean pollutant levels per zone (grouped bar) ---
    ax = axes[0, 0]
    zone_pollutant = df.groupby("climate_zone")[aq_cols].mean()
    zone_pollutant = zone_pollutant.reindex(zone_order)
    zone_pollutant.columns = [AQ_COLUMNS.get(c, c) for c in aq_cols]

    zone_pollutant.plot(kind="bar", ax=ax, edgecolor="white", alpha=0.85)
    ax.set_title("Mean Pollutant Levels by Climate Zone", fontsize=13, fontweight="bold")
    ax.set_xlabel("Climate Zone")
    ax.set_ylabel("Mean Concentration")
    ax.legend(title="Pollutant", fontsize=8, loc="upper right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 2: pollutant distribution (box) for top 4 pollutants ---
    ax = axes[0, 1]
    top_pollutants = aq_cols[:4]
    plot_df = df[df["climate_zone"].isin(zone_order)]

    # Melt for seaborn: pick the first available pollutant for a clean boxplot
    if len(top_pollutants) >= 1:
        # Show PM2.5 by zone as representative
        col = "air_quality_PM2.5" if "air_quality_PM2.5" in top_pollutants else top_pollutants[0]
        palette = {z: ZONE_COLORS.get(z, "gray") for z in zone_order}
        sns.boxplot(
            data=plot_df, x="climate_zone", y=col,
            order=zone_order, palette=palette, ax=ax,
        )
        label = AQ_COLUMNS.get(col, col)
        ax.set_title(f"{label} Distribution by Zone", fontsize=13, fontweight="bold")
        ax.set_xlabel("Climate Zone")
        ax.set_ylabel(f"{label} Concentration")
        ax.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: pollution vs temperature hexbin (PM2.5 vs temp) ---
    ax = axes[1, 0]
    if "air_quality_PM2.5" in df.columns:
        valid = df[["temperature_celsius", "air_quality_PM2.5"]].dropna()
        if len(valid) > 100:
            hb = ax.hexbin(
                valid["temperature_celsius"], valid["air_quality_PM2.5"],
                gridsize=40, cmap="YlOrRd", mincnt=1,
            )
            cbar = plt.colorbar(hb, ax=ax, shrink=0.8)
            cbar.set_label("Count")
            ax.set_xlabel("Temperature (°C)")
            ax.set_ylabel("PM2.5 Concentration")
            ax.set_title("PM2.5 vs Temperature (Hexbin Density)", fontsize=13, fontweight="bold")
            ax.grid(True, alpha=0.3)

    # --- Panel 4: pollution vs wind speed hexbin ---
    ax = axes[1, 1]
    if "air_quality_PM10" in df.columns:
        valid = df[["wind_kph", "air_quality_PM10"]].dropna()
        if len(valid) > 100:
            hb = ax.hexbin(
                valid["wind_kph"], valid["air_quality_PM10"],
                gridsize=40, cmap="YlGnBu", mincnt=1,
            )
            cbar = plt.colorbar(hb, ax=ax, shrink=0.8)
            cbar.set_label("Count")
            ax.set_xlabel("Wind Speed (kph)")
            ax.set_ylabel("PM10 Concentration")
            ax.set_title("PM10 vs Wind Speed (Hexbin Density)", fontsize=13, fontweight="bold")
            ax.grid(True, alpha=0.3)

    plt.suptitle("Pollution Patterns Analysis", fontsize=16, fontweight="bold", y=0.99)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "environmental" / "pollution_patterns.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {path}")

    return fig


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_environmental_impact_analysis(df: pd.DataFrame = None, save: bool = True) -> dict:
    """Execute the full environmental impact analysis pipeline.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Pre-loaded weather dataframe. If ``None``, loads the cleaned parquet.
    save : bool
        Whether to persist visualizations to disk.

    Returns
    -------
    dict
        Dictionary containing correlation matrices, zone/season AQ statistics,
        and generated figure objects.
    """
    logger.info("Starting environmental impact analysis pipeline")

    # Load data if not provided
    if df is None:
        df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")

    df = _ensure_climate_zone(df)
    df = create_composite_aqi(df)

    results = {}

    # Compute correlation matrices
    results["aq_weather_correlations"] = compute_aq_weather_correlations(df)
    results["aq_full_correlations"] = compute_aq_full_correlations(df)

    # Compute grouped statistics
    results["aq_by_zone"] = compute_aq_by_zone(df)
    results["aq_by_season"] = compute_aq_by_season(df)

    # Store the enriched dataframe
    results["enriched_df"] = df

    # Generate visualizations
    results["fig_aq_weather_scatter"] = plot_aq_weather_scatter(df, save=save)
    results["fig_aq_correlation_heatmap"] = plot_aq_correlation_heatmap(df, save=save)
    results["fig_aq_by_season_zone"] = plot_aq_by_season_zone(df, save=save)
    results["fig_pollution_patterns"] = plot_pollution_patterns(df, save=save)

    # Log key findings
    cross_corr = results["aq_weather_correlations"]
    if not cross_corr.empty:
        logger.info("Strongest AQ-weather correlations:")
        stacked = cross_corr.stack().reset_index()
        stacked.columns = ["pollutant", "weather_param", "correlation"]
        stacked["abs_corr"] = stacked["correlation"].abs()
        top = stacked.nlargest(5, "abs_corr")
        for _, row in top.iterrows():
            logger.info(
                f"  {AQ_COLUMNS.get(row['pollutant'], row['pollutant'])} vs "
                f"{WEATHER_COLUMNS.get(row['weather_param'], row['weather_param'])}: "
                f"r={row['correlation']:.3f}"
            )

    logger.info("Environmental impact analysis complete")
    return results


if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    run_environmental_impact_analysis()
