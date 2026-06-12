"""
Centralized configuration for the weather forecasting project.
All paths, constants, and hyperparameters are defined here.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INTERIM_DATA_DIR = DATA_DIR / "interim"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REFERENCES_DIR = PROJECT_ROOT / "references"

RAW_DATASET_FILENAME = "GlobalWeatherRepository.csv"
RAW_DATASET_PATH = RAW_DATA_DIR / RAW_DATASET_FILENAME

for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, INTERIM_DATA_DIR,
          MODELS_DIR, FIGURES_DIR, VISUALIZATIONS_DIR, NOTEBOOKS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TEMPERATURE_COLS = ["temperature_celsius", "temperature_fahrenheit",
                    "feels_like_celsius", "feels_like_fahrenheit"]
WIND_COLS = ["wind_mph", "wind_kph", "wind_degree", "gust_mph", "gust_kph"]
PRESSURE_COLS = ["pressure_mb", "pressure_in"]
PRECIPITATION_COLS = ["precip_mm", "precip_in"]
AIR_QUALITY_COLS = [
    "air_quality_Carbon_Monoxide", "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5", "air_quality_PM10",
    "air_quality_us-epa-index", "air_quality_gb-defra-index",
]
GEO_COLS = ["country", "location_name", "latitude", "longitude", "timezone"]
TIME_COLS = ["last_updated", "last_updated_epoch"]

TARGET_COL = "temperature_celsius"

PHYSICAL_LIMITS = {
    "temperature_celsius": (-89.2, 56.7),
    "temperature_fahrenheit": (-128.6, 134.1),
    "humidity": (0, 100),
    "cloud": (0, 100),
    "pressure_mb": (870, 1084),
    "uv_index": (0, 16),
    "visibility_km": (0, 300),
    "wind_kph": (0, 400),
    "precip_mm": (0, 2000),
}

FORECAST_HORIZONS = {
    "short": 7,
    "medium": 14,
    "long": 30,
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
