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
from src.analytics import filter_incidents, incident_quality_report
from src.vision import EventDetection, OpenCVHOGPersonDetector, VisionAPIError, _parse_vision_json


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


def test_streamlit_entry_point_defaults_to_public_demo_without_secrets(monkeypatch):
    monkeypatch.delenv("SAFEGUARD_DEMO_MODE", raising=False)
    app = AppTest.from_file("dashboard/app.py").run()
    assert not app.exception
    assert any("DEMO MODE" in element.value for element in app.warning)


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



def test_incident_filters_and_quality_report():
    incidents = generate_demo_incidents(days=14)
    start = incidents["timestamp"].min().date()
    filtered = filter_incidents(incidents, area_id="demo-area-north", category="theft", start_date=start)
    assert not filtered.empty
    assert set(filtered["area_id"]) == {"demo-area-north"}
    assert set(filtered["category"]) == {"theft"}
    report = incident_quality_report(incidents)
    assert report["rows"] == len(incidents)
    assert report["synthetic_rows"] == len(incidents)
    assert report["non_synthetic_rows"] == 0


def test_hog_video_detector_returns_cautious_observation_contract():
    import numpy as np
    detector = OpenCVHOGPersonDetector()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = detector.detect(blank, timestamp_seconds=1.0)
    assert isinstance(detections, list)
    assert all(isinstance(item, EventDetection) for item in detections)
    assert all(0 <= item.confidence <= 1 for item in detections)



def test_gemini_vision_parser_limits_labels_and_marks_review_required():
    evidence = [{"timestamp_seconds": 4.5}, {"timestamp_seconds": 9.0}]
    raw = """```json
    {"frames": [
      {"frame_index": 0, "event_type": "visible_smoke_or_flame", "review_priority": "high",
       "confidence": 0.82, "description": "Visible smoke near the doorway."},
      {"frame_index": 1, "event_type": "person_is_a_criminal", "review_priority": "critical",
       "confidence": 1.4, "description": "Unsupported label."}
    ]}
    ```"""
    rows = _parse_vision_json(raw, evidence)
    assert rows[0]["timestamp_seconds"] == 4.5
    assert rows[0]["event_type"] == "visible_smoke_or_flame"
    assert rows[0]["review_priority"] == "high"
    assert rows[0]["human_review_required"] is True
    assert rows[1]["event_type"] == "uncertain"
    assert rows[1]["review_priority"] == "medium"
    assert rows[1]["confidence_uncalibrated"] == 1.0


def test_gemini_vision_parser_rejects_non_json_response():
    with pytest.raises(VisionAPIError, match="readable JSON"):
        _parse_vision_json("I cannot provide structured observations.", [{"timestamp_seconds": 0.0}])
