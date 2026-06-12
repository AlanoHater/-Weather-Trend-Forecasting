"""
Basic tests for data processing pipeline.
"""

import pandas as pd
import numpy as np
import pytest

from src.utils.helpers import validate_physical_limits, add_temporal_features


@pytest.fixture
def sample_weather_df():
    data = {
        "last_updated_epoch": [1715849100, 1715935500, 1716021900],
        "timezone": ["Asia/Kabul", "Europe/London", "America/New_York"],
        "temperature_celsius": [25.0, 18.5, 30.2],
        "humidity": [45, 70, 55],
        "latitude": [34.52, 51.51, 40.71],
        "longitude": [69.18, -0.13, -74.01],
    }
    return pd.DataFrame(data)


def test_validate_physical_limits_removes_outliers():
    df = pd.DataFrame({
        "temperature_celsius": [20.0, 100.0, -100.0, 25.0],
        "humidity": [50, 150, 30, 60],
    })
    limits = {
        "temperature_celsius": (-89.2, 56.7),
        "humidity": (0, 100),
    }
    result = validate_physical_limits(df, limits)
    assert len(result) == 2
    assert list(result["temperature_celsius"]) == [20.0, 25.0]


def test_validate_physical_limits_keeps_valid_data():
    df = pd.DataFrame({
        "temperature_celsius": [20.0, 25.0, 30.0],
    })
    limits = {"temperature_celsius": (-89.2, 56.7)}
    result = validate_physical_limits(df, limits)
    assert len(result) == 3


def test_add_temporal_features(sample_weather_df):
    from src.utils.helpers import convert_to_utc
    df = convert_to_utc(sample_weather_df)
    result = add_temporal_features(df)
    assert "year" in result.columns
    assert "month" in result.columns
    assert "season" in result.columns
    assert "month_sin" in result.columns
    assert "hour_sin" in result.columns
    assert len(result) == 3
