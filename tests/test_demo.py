import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.demo import build_demo_forecasts
from dashboard.mode import demo_mode_enabled
from src.demo import (
    build_demo_signals,
    fuse_demo_signals,
    generate_demo_incidents,
    generate_demo_sensor_readings,
    transition_demo_alert,
)
from src.historical import load_model, predict_area, save_model, train_evaluate


def test_demo_mode_setting_parses_explicit_values():
    assert demo_mode_enabled("true")
    assert demo_mode_enabled(" YES ")
    assert not demo_mode_enabled("false")
    assert not demo_mode_enabled(None)


def test_synthetic_incidents_are_reproducible_and_labeled():
    first = generate_demo_incidents(days=14)
    second = generate_demo_incidents(days=14)
    pd.testing.assert_frame_equal(first, second)
    assert first["synthetic"].all()
    assert first["area_id"].nunique() == 3
    with pytest.raises(ValueError, match="at least 10"):
        generate_demo_incidents(days=9)


def test_synthetic_alerts_are_reproducible_and_labeled():
    incidents = generate_demo_incidents(days=14)
    sensors = generate_demo_sensor_readings(periods=24)
    first = fuse_demo_signals(build_demo_signals(incidents, sensors))
    second = fuse_demo_signals(build_demo_signals(incidents, sensors))
    assert first == second
    assert all(alert["synthetic"] for alert in first)
    assert all(signal["synthetic"] for alert in first for signal in alert["source_signals"])


def test_streamlit_entry_point_opens_without_login_in_demo_mode(monkeypatch):
    monkeypatch.setenv("SAFEGUARD_DEMO_MODE", "true")
    app = AppTest.from_file("dashboard/app.py").run()
    assert not app.exception
    assert any("DEMO MODE" in element.value for element in app.warning)
    assert not any("Sign in" in element.value for element in app.subheader)


def test_streamlit_entry_point_falls_back_to_login_without_secrets(monkeypatch):
    monkeypatch.delenv("SAFEGUARD_DEMO_MODE", raising=False)
    app = AppTest.from_file("dashboard/app.py").run()
    assert not app.exception
    assert any("Sign in" in element.value for element in app.subheader)


def test_demo_script_runs_as_a_standalone_streamlit_app():
    app = AppTest.from_file("dashboard/demo.py").run()
    assert not app.exception
    assert any("DEMO MODE" in element.value for element in app.warning)


def test_demo_model_trains_forecasts_and_round_trips(tmp_path):
    incidents = generate_demo_incidents(days=28)
    model, metrics = train_evaluate(incidents)
    assert metrics["training_data_synthetic"] is True
    assert metrics["split"].startswith("chronological")
    assert all("mean_poisson_deviance" in row for row in metrics["regression_comparisons"].values())
    forecast = predict_area(model, "demo-area-north", "2025-07-01")
    assert forecast >= 0
    forecasts = build_demo_forecasts(model, incidents)
    pd.testing.assert_frame_equal(forecasts, build_demo_forecasts(model, incidents))
    assert forecasts["synthetic"].all()
    assert forecasts["forecast_for"].min() == incidents["timestamp"].max().normalize() + pd.Timedelta(days=1)

    save_model(model, tmp_path, metrics)
    loaded = load_model(tmp_path / "poisson_area_model.joblib")
    assert predict_area(loaded, "demo-area-north", "2025-07-01") == pytest.approx(forecast)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_model(tmp_path / "missing.joblib")


def test_sensor_data_quality_is_anomaly_and_explained():
    sensors = generate_demo_sensor_readings(periods=24)
    assert sensors["synthetic"].all()
    assert sensors["anomaly"].any()
    invalid = sensors[sensors["value"].isna()].iloc[0]
    assert invalid["anomaly"]
    assert "Missing or invalid" in invalid["explanation"]


def test_fusion_preserves_duplicate_sources_and_alert_lifecycle():
    incidents = generate_demo_incidents(days=14)
    sensors = generate_demo_sensor_readings(periods=24)
    signals = build_demo_signals(incidents, sensors)
    repeated = {
        "area_id": "demo-area-north",
        "event_category": "smoke",
        "source": "incident_report",
        "confidence": None,
        "verified": False,
        "explanation": "A second synthetic source.",
        "evidence": [],
    }
    signals.extend([
        {
            "area_id": "demo-area-north",
            "event_category": "smoke",
            "source": "sensor",
            "confidence": None,
            "verified": False,
            "explanation": "Synthetic smoke threshold crossed.",
            "evidence": [],
        },
        repeated,
    ])
    alerts = fuse_demo_signals(signals)
    alert = next(
        item for item in alerts
        if item["area_id"] == "demo-area-north" and item["event_category"] == "smoke"
    )
    assert alert["sources"] == ["sensor", "incident_report"]
    assert "Synthetic smoke threshold crossed" in alert["explanation"]
    with pytest.raises(ValueError, match="human review note"):
        transition_demo_alert(alert, "verify", "")
    verified = transition_demo_alert(alert, "verify", "Reviewed in demo.")
    assigned = transition_demo_alert(verified, "assign", "Demo response recorded.")
    resolved = transition_demo_alert(assigned, "resolve", "Demo alert resolved.")
    assert resolved["status"] == "resolved"
    assert len(resolved["notes"]) == 3
    with pytest.raises(ValueError, match="not valid"):
        transition_demo_alert(resolved, "verify", "Invalid transition.")
