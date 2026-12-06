from dataclasses import dataclass
import math


DEFAULT_THRESHOLDS = {
    "smoke": 0.7,
    "smoke_level": 0.7,
    "temperature_c": 70.0,
    "temperature": 70.0,
    "lighting_lux": 2.0,
}


@dataclass(frozen=True)
class AnomalyResult:
    anomaly: bool
    critical: bool
    score: float
    explanation: str


def detect_anomaly(metric: str, value: float | None, thresholds: dict[str, float] | None = None) -> AnomalyResult:
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    key = metric.strip().lower()
    threshold = limits.get(key)
    if threshold is None:
        return AnomalyResult(False, False, 0.0, "No configured safety threshold for this metric.")
    if value is None or not math.isfinite(value):
        return AnomalyResult(True, False, 1.0, "Missing or invalid sensor reading; verify the sensor before interpreting it.")
    if value < 0:
        return AnomalyResult(True, False, 1.0, "Negative reading is outside the configured valid range.")
    anomaly = value >= threshold if key != "lighting_lux" else value <= threshold
    critical = anomaly and key in {"smoke", "smoke_level", "temperature_c", "temperature"}
    ratio = (value / threshold) if key != "lighting_lux" else (threshold / max(value, 1e-9))
    score = min(1.0, max(0.0, ratio - 1.0)) if anomaly else 0.0
    explanation = (
        f"{metric} reading {value:g} crosses configured threshold {threshold:g}."
        if anomaly
        else f"{metric} reading {value:g} is within configured threshold {threshold:g}."
    )
    return AnomalyResult(anomaly, critical, score, explanation)
