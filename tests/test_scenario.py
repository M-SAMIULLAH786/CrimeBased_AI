import pandas as pd
import pytest

from src.scenario import build_scenario_comparison


def test_scenario_applies_percentage_to_full_window_average():
    frame = pd.DataFrame({
        "timestamp": ["2026-12-01T10:00:00Z", "2026-12-03T10:00:00Z", "2026-12-03T11:00:00Z"],
        "area_id": ["A", "A", "A"],
    })
    result = build_scenario_comparison(frame, area_id="A", lookback_days=3, change_pct=100, projection_days=7)
    assert result["baseline_records"] == 3
    assert result["baseline_daily_average"] == 1.0
    assert result["scenario_daily_average"] == 2.0
    assert result["scenario_total"] == 14.0


def test_empty_area_returns_zero_baseline():
    frame = pd.DataFrame({"timestamp": ["2026-12-01T00:00:00Z"], "area_id": ["A"]})
    result = build_scenario_comparison(frame, area_id="B")
    assert result["baseline_records"] == 0
    assert result["scenario_total"] == 0


def test_invalid_parameters_are_rejected():
    frame = pd.DataFrame({"timestamp": [], "area_id": []})
    with pytest.raises(ValueError):
        build_scenario_comparison(frame, area_id="A", lookback_days=0)
    with pytest.raises(ValueError):
        build_scenario_comparison(frame, area_id="A", change_pct=-101)
