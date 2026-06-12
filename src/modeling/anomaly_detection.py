"""
Anomaly detection module for weather data.

Implements four complementary anomaly detection strategies:
  1. Isolation Forest  — multivariate, tree-based outlier scoring
  2. Z-score           — univariate threshold on standard deviations
  3. DBSCAN            — density-based spatial clustering of anomalies
  4. IQR               — statistical inter-quartile range method

Each method labels observations as normal (0) or anomalous (1).
Visualisations and summary statistics are saved automatically.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, TARGET_COL
from src.utils.io import load_dataframe

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MULTIVARIATE_COLS = [
    "temperature_celsius",
    "humidity",
    "pressure_mb",
    "wind_kph",
    "precip_mm",
    "cloud",
    "uv_index",
]

ZSCORE_THRESHOLD = 3.0
DBSCAN_EPS = 0.5
DBSCAN_MIN_SAMPLES = 5
IFOREST_CONTAMINATION = 0.05
IFOREST_N_ESTIMATORS = 200
IQR_MULTIPLIER = 1.5


# ---------------------------------------------------------------------------
# Detection methods
# ---------------------------------------------------------------------------

def detect_isolation_forest(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Flag anomalies using an Isolation Forest on *cols*.

    Returns a binary array where 1 = anomaly, 0 = normal.
    """
    available = [c for c in cols if c in df.columns]
    if len(available) < 2:
        logger.warning("Not enough columns for Isolation Forest; returning all-normal")
        return np.zeros(len(df), dtype=int)

    subset = df[available].dropna()
    scaler = StandardScaler()
    X = scaler.fit_transform(subset)

    model = IsolationForest(
        n_estimators=IFOREST_N_ESTIMATORS,
        contamination=IFOREST_CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    )
    preds = model.fit_predict(X)

    # IsolationForest: -1 = anomaly, 1 = normal
    labels = np.ones(len(df), dtype=int)
    valid_idx = subset.index
    labels[valid_idx] = np.where(preds == -1, 1, 0)

    n_anomalies = labels.sum()
    logger.info(f"Isolation Forest detected {n_anomalies} anomalies ({n_anomalies / len(df) * 100:.1f}%)")
    return labels


def detect_zscore(df: pd.DataFrame, cols: list[str], threshold: float = ZSCORE_THRESHOLD) -> np.ndarray:
    """Flag anomalies when *any* of *cols* has |z| > threshold.

    Returns a binary array where 1 = anomaly, 0 = normal.
    """
    available = [c for c in cols if c in df.columns]
    labels = np.zeros(len(df), dtype=int)

    for col in available:
        series = df[col]
        mean = series.mean()
        std = series.std()
        if std == 0:
            continue
        z = np.abs((series - mean) / std)
        labels |= (z > threshold).astype(int)

    n_anomalies = labels.sum()
    logger.info(f"Z-score (|z|>{threshold}) detected {n_anomalies} anomalies ({n_anomalies / len(df) * 100:.1f}%)")
    return labels


def detect_dbscan(df: pd.DataFrame, cols: list[str],
                  eps: float = DBSCAN_EPS,
                  min_samples: int = DBSCAN_MIN_SAMPLES) -> np.ndarray:
    """Flag anomalies as noise points from DBSCAN on *cols*.

    Returns a binary array where 1 = anomaly (noise), 0 = normal.
    """
    available = [c for c in cols if c in df.columns]
    if len(available) < 2:
        logger.warning("Not enough columns for DBSCAN; returning all-normal")
        return np.zeros(len(df), dtype=int)

    subset = df[available].dropna()
    scaler = StandardScaler()
    X = scaler.fit_transform(subset)

    clustering = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = clustering.fit_predict(X)

    labels = np.ones(len(df), dtype=int)
    valid_idx = subset.index
    # DBSCAN: -1 = noise (anomaly), >=0 = cluster membership
    labels[valid_idx] = np.where(cluster_labels == -1, 1, 0)

    n_anomalies = labels.sum()
    logger.info(f"DBSCAN (eps={eps}) detected {n_anomalies} anomalies ({n_anomalies / len(df) * 100:.1f}%)")
    return labels


def detect_iqr(df: pd.DataFrame, cols: list[str], multiplier: float = IQR_MULTIPLIER) -> np.ndarray:
    """Flag anomalies using the IQR method on *any* of *cols*.

    A point is anomalous if it falls below Q1 - multiplier*IQR or
    above Q3 + multiplier*IQR for at least one column.

    Returns a binary array where 1 = anomaly, 0 = normal.
    """
    available = [c for c in cols if c in df.columns]
    labels = np.zeros(len(df), dtype=int)

    for col in available:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        outlier_mask = (df[col] < lower) | (df[col] > upper)
        labels |= outlier_mask.fillna(False).astype(int)

    n_anomalies = labels.sum()
    logger.info(f"IQR (x{multiplier}) detected {n_anomalies} anomalies ({n_anomalies / len(df) * 100:.1f}%)")
    return labels


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _get_time_index(df: pd.DataFrame) -> pd.Series:
    """Return a datetime index for plotting; fall back to integer range."""
    if "datetime_utc" in df.columns:
        return pd.to_datetime(df["datetime_utc"])
    if "last_updated" in df.columns:
        return pd.to_datetime(df["last_updated"])
    return pd.Series(range(len(df)))


def plot_anomaly_timeline(df: pd.DataFrame, labels_dict: dict[str, np.ndarray],
                          save: bool = True) -> plt.Figure:
    """Plot TARGET_COL time series with anomalies highlighted per method."""
    time_idx = _get_time_index(df)
    target = df[TARGET_COL]

    n_methods = len(labels_dict)
    fig, axes = plt.subplots(n_methods, 1, figsize=(16, 4 * n_methods), sharex=True)
    if n_methods == 1:
        axes = [axes]

    colors = {"Isolation Forest": "#E53935", "Z-score": "#FB8C00",
              "DBSCAN": "#8E24AA", "IQR": "#1E88E5"}

    for ax, (name, labels) in zip(axes, labels_dict.items()):
        normal_mask = labels == 0
        anomaly_mask = labels == 1

        ax.plot(time_idx, target, linewidth=0.4, color="#90A4AE", alpha=0.6, label="Normal")
        anom_times = time_idx[anomaly_mask]
        anom_vals = target[anomaly_mask]
        ax.scatter(anom_times, anom_vals, s=12, color=colors.get(name, "#F44336"),
                   alpha=0.7, edgecolors="none", label=f"Anomalies ({anomaly_mask.sum()})")
        ax.set_ylabel(f"{TARGET_COL.replace('_', ' ').title()}")
        ax.set_title(f"{name} Anomaly Detection", fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date / Time")
    fig.suptitle("Anomaly Detection Comparison", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "anomaly_detection_timeline.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved anomaly timeline to {path}")

    return fig


def plot_anomaly_scatter(df: pd.DataFrame, labels_dict: dict[str, np.ndarray],
                         save: bool = True) -> plt.Figure:
    """2-D scatter of TARGET_COL vs humidity, coloured by consensus anomaly."""
    available = [c for c in [TARGET_COL, "humidity"] if c in df.columns]
    if len(available) < 2:
        logger.warning("Skipping anomaly scatter — need at least 2 columns")
        return None

    # Consensus: flagged by >=2 methods
    all_labels = np.array(list(labels_dict.values()))
    consensus = (all_labels.sum(axis=0) >= 2).astype(int)

    fig, ax = plt.subplots(figsize=(12, 7))
    normal = consensus == 0
    anomaly = consensus == 1

    ax.scatter(df.loc[normal, TARGET_COL], df.loc[normal, "humidity"],
               s=8, alpha=0.3, color="#4CAF50", label=f"Normal ({normal.sum()})")
    ax.scatter(df.loc[anomaly, TARGET_COL], df.loc[anomaly, "humidity"],
               s=14, alpha=0.7, color="#F44336", edgecolors="white", linewidths=0.3,
               label=f"Anomaly ({anomaly.sum()})")

    ax.set_xlabel("Temperature (°C)", fontsize=12)
    ax.set_ylabel("Humidity (%)", fontsize=12)
    ax.set_title("Consensus Anomalies (flagged by ≥2 methods)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "anomaly_consensus_scatter.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved consensus scatter to {path}")

    return fig


def plot_anomaly_distribution(df: pd.DataFrame, labels_dict: dict[str, np.ndarray],
                              save: bool = True) -> plt.Figure:
    """Bar chart comparing anomaly counts across methods and a consensus bar."""
    methods = list(labels_dict.keys())
    counts = [int(labels_dict[m].sum()) for m in methods]

    all_labels = np.array(list(labels_dict.values()))
    consensus_count = int((all_labels.sum(axis=0) >= 2).sum())

    methods.append("Consensus (≥2)")
    counts.append(consensus_count)

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = ["#E53935", "#FB8C00", "#8E24AA", "#1E88E5", "#455A64"]
    bars = ax.bar(methods, counts, color=palette[: len(methods)], alpha=0.85, edgecolor="white")

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                str(count), ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_ylabel("Number of Anomalies", fontsize=12)
    ax.set_title("Anomaly Counts by Detection Method", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "anomaly_counts_comparison.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved anomaly counts chart to {path}")

    return fig


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def compute_anomaly_summary(df: pd.DataFrame, labels_dict: dict[str, np.ndarray]) -> pd.DataFrame:
    """For each method, compute mean / std of key columns for normal vs anomalous rows."""
    numeric_cols = [c for c in MULTIVARIATE_COLS if c in df.columns]
    rows = []

    for method, labels in labels_dict.items():
        normal_df = df.loc[labels == 0, numeric_cols]
        anomaly_df = df.loc[labels == 1, numeric_cols]

        for col in numeric_cols:
            rows.append({
                "method": method,
                "column": col,
                "normal_mean": normal_df[col].mean(),
                "normal_std": normal_df[col].std(),
                "anomaly_mean": anomaly_df[col].mean(),
                "anomaly_std": anomaly_df[col].std(),
                "n_normal": len(normal_df),
                "n_anomaly": len(anomaly_df),
            })

    summary = pd.DataFrame(rows)

    summary_path = FIGURES_DIR / "anomaly_summary_statistics.csv"
    summary.to_csv(summary_path, index=False)
    logger.info(f"Saved anomaly summary statistics to {summary_path}")

    return summary


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_anomaly_detection(df: pd.DataFrame = None, save: bool = True) -> dict:
    """Run all anomaly detection methods and return a consolidated results dict.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Pre-loaded weather data.  If *None*, the cleaned parquet is loaded
        from ``PROCESSED_DATA_DIR``.
    save : bool
        Whether to persist visualisations and CSV summaries to ``FIGURES_DIR``.

    Returns
    -------
    dict with keys:
        anomaly_labels  — dict mapping method name → binary np.ndarray
        anomaly_counts  — dict mapping method name → int count
        consensus       — binary np.ndarray (flagged by ≥2 methods)
        figures         — dict of matplotlib Figure objects
        summary         — pd.DataFrame with per-method statistics
    """
    if df is None:
        df = load_dataframe(PROCESSED_DATA_DIR / "cleaned_weather.parquet")

    logger.info(f"Starting anomaly detection on {len(df)} rows")

    # --- Run each detector ---------------------------------------------------
    labels_iforest = detect_isolation_forest(df, MULTIVARIATE_COLS)
    labels_zscore = detect_zscore(df, MULTIVARIATE_COLS)
    labels_dbscan = detect_dbscan(df, MULTIVARIATE_COLS)
    labels_iqr = detect_iqr(df, MULTIVARIATE_COLS)

    labels_dict = {
        "Isolation Forest": labels_iforest,
        "Z-score": labels_zscore,
        "DBSCAN": labels_dbscan,
        "IQR": labels_iqr,
    }

    # --- Consensus (majority vote: ≥2 methods agree) -------------------------
    all_labels = np.array(list(labels_dict.values()))
    consensus = (all_labels.sum(axis=0) >= 2).astype(int)
    labels_dict["Consensus"] = consensus

    anomaly_counts = {name: int(lbls.sum()) for name, lbls in labels_dict.items()}
    logger.info(f"Anomaly counts: {anomaly_counts}")

    # --- Visualisations ------------------------------------------------------
    figures = {}
    figures["timeline"] = plot_anomaly_timeline(df, labels_dict, save=save)
    figures["scatter"] = plot_anomaly_scatter(df, labels_dict, save=save)
    figures["distribution"] = plot_anomaly_distribution(df, labels_dict, save=save)

    # --- Summary statistics --------------------------------------------------
    summary = compute_anomaly_summary(df, labels_dict)

    logger.info("Anomaly detection complete")

    return {
        "anomaly_labels": labels_dict,
        "anomaly_counts": anomaly_counts,
        "consensus": consensus,
        "figures": figures,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.utils.logging import setup_logging
    setup_logging()
    run_anomaly_detection()
