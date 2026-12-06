from src.anomaly import detect_anomaly
from src.fusion import evaluate_signal


def test_sensor_threshold_and_noncritical_unknown_metric():
    assert detect_anomaly("smoke", 0.8).critical
    missing = detect_anomaly("temperature_c", float("nan"))
    assert missing.anomaly and not missing.critical
    assert "Missing or invalid" in missing.explanation
    result = detect_anomaly("custom_metric", 999)
    assert not result.anomaly
    assert "No configured" in result.explanation


def test_verified_emergency_not_suppressed_by_historical_risk():
    result = evaluate_signal(category="emergency", source="emergency_report", confidence=1.0, verified=True)
    assert result.create_alert
    assert result.priority == "critical"
    assert "not suppressed" in result.reason


def test_historical_signal_is_advisory_only():
    result = evaluate_signal(category="historical_advisory", source="historical_advisory", confidence=0.9, verified=False)
    assert result.priority == "advisory"
    assert "not a prediction about a person" in result.recommendation
