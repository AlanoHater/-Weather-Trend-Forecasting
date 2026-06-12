"""
Geospatial visualization module.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from loguru import logger

from src.config import FIGURES_DIR


def plot_temperature_map(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(16, 8))

    location_temp = df.groupby(["latitude", "longitude"])["temperature_celsius"].mean().reset_index()

    scatter = ax.scatter(
        location_temp["longitude"], location_temp["latitude"],
        c=location_temp["temperature_celsius"], cmap="RdYlBu_r",
        s=5, alpha=0.6, edgecolors="none",
    )

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.6)
    cbar.set_label("Temperature (°C)")

    ax.set_title("Global Temperature Distribution")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "temperature_world_map.png", bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure: {FIGURES_DIR / 'temperature_world_map.png'}")
    return fig


def plot_climate_zones(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    if "climate_zone" not in df.columns:
        logger.warning("climate_zone column not found. Run create_climate_zone() first.")
        return None

    fig, ax = plt.subplots(figsize=(16, 8))

    zone_colors = {
        "Tropical": "#FF5722",
        "Subtropical": "#FF9800",
        "Temperate": "#4CAF50",
        "Subarctic": "#2196F3",
        "Polar": "#9C27B0",
    }

    for zone, color in zone_colors.items():
        zone_data = df[df["climate_zone"] == zone]
        if len(zone_data) > 0:
            sample = zone_data.drop_duplicates(subset=["location_name"]).sample(
                min(500, len(zone_data.drop_duplicates(subset=["location_name"]))),
                random_state=42,
            )
            ax.scatter(sample["longitude"], sample["latitude"],
                      c=color, s=5, alpha=0.5, label=zone, edgecolors="none")

    ax.set_title("Climate Zones by Location")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "climate_zones_map.png", bbox_inches="tight", dpi=150)
        logger.info(f"Saved figure: {FIGURES_DIR / 'climate_zones_map.png'}")
    return fig
