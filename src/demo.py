from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.anomaly import detect_anomaly
from src.fusion import evaluate_signal


DEMO_AREAS = [
    ("demo-area-north", 41.90, -87.70),
    ("demo-area-central", 41.88, -87.63),
    ("demo-area-south", 41.82, -87.65),
]


def generate_demo_incidents(days: int = 180, seed: int = 42) -> pd.DataFrame:
    if days < 10:
        raise ValueError("Generate at least 10 days for a chronological model holdout.")
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for day in range(days):
        for area_index, (area_id, latitude, longitude) in enumerate(DEMO_AREAS):
            count = rng.poisson(1.2 + area_index * 0.2 + (0.25 if day % 7 == 4 else 0))
            for _ in range(count):
                timestamp = start + timedelta(days=day, minutes=int(rng.integers(0, 1440)))
                rows.append({
                    "timestamp": timestamp,
                    "area_id": area_id,
                    "latitude": latitude + float(rng.normal(0, 0.002)),
                    "longitude": longitude + float(rng.normal(0, 0.002)),
                    "category": str(rng.choice(["theft", "traffic", "property"])),
                    "synthetic": True,
                })
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def generate_demo_sensor_readings(seed: int = 42, periods: int = 72) -> pd.DataFrame:
    if periods < 12:
        raise ValueError("Generate at least 12 periods for a useful sensor timeline.")
    rng = np.random.default_rng(seed)
    start = datetime(2025, 6, 30, tzinfo=timezone.utc)
    metrics = {
        "temperature_c": ("C", 22.0, 2.5),
        "smoke": ("level", 0.08, 0.035),
        "lighting_lux": ("lux", 80.0, 18.0),
    }
    rows = []
    for area_index, (area_id, _, _) in enumerate(DEMO_AREAS):
        for metric, (unit, center, spread) in metrics.items():
            values = rng.normal(center, spread, periods)
            values = np.maximum(values, 0)
            if metric == "temperature_c":
                values[-3] = 76.0 + area_index
            elif metric == "smoke":
                values[-8] = 0.92
            elif metric == "lighting_lux":
                values[-12] = 0.4
            for index, value in enumerate(values):
                rows.append({
                    "sensor_id": f"demo-{area_index}-{metric}",
                    "area_id": area_id,
                    "metric": metric,
                    "value": float(value),
                    "unit": unit,
                    "observed_at": start + timedelta(hours=index),
                    "synthetic": True,
                })
    rows.append({
        "sensor_id": "demo-missing-reading",
        "area_id": DEMO_AREAS[0][0],
        "metric": "smoke",
        "value": float("nan"),
        "unit": "level",
        "observed_at": start + timedelta(hours=periods - 1),
        "synthetic": True,
    })
    frame = pd.DataFrame(rows)
    results = frame.apply(
        lambda row: detect_anomaly(row["metric"], row["value"]),
        axis=1,
    )
    frame["anomaly"] = [result.anomaly for result in results]
    frame["critical"] = [result.critical for result in results]
    frame["explanation"] = [result.explanation for result in results]
    return frame.sort_values("observed_at").reset_index(drop=True)


def build_demo_signals(incidents: pd.DataFrame, sensors: pd.DataFrame) -> list[dict]:
    signals = []
    latest = incidents.sort_values("timestamp").iloc[-1]
    latest_timestamp = pd.Timestamp(latest["timestamp"]).isoformat()
    for area_id in sorted(incidents["area_id"].unique()):
        signals.append({
            "area_id": area_id,
            "event_category": "historical_advisory",
            "source": "historical_advisory",
            "confidence": None,
            "verified": False,
            "explanation": "Synthetic historical area-level counts; not evidence of a current event.",
            "observed_at": latest_timestamp,
            "synthetic": True,
            "evidence": [],
        })

    signals.append({
        "area_id": latest["area_id"],
        "event_category": str(latest["category"]),
        "source": "incident_report",
        "confidence": None,
        "verified": False,
        "explanation": "Synthetic incident report generated for demonstration.",
        "observed_at": pd.Timestamp(latest["timestamp"]).isoformat(),
        "synthetic": True,
        "evidence": [],
    })

    anomalies = sensors[sensors["anomaly"]]
    for _, row in anomalies.iterrows():
        category = {
            "smoke": "smoke",
            "temperature_c": "equipment_fault",
            "lighting_lux": "equipment_fault",
        }.get(row["metric"], "sensor_data_quality")
        signals.append({
            "area_id": row["area_id"],
            "event_category": category,
            "source": "sensor",
            "confidence": None,
            "verified": False,
            "explanation": row["explanation"],
            "observed_at": pd.Timestamp(row["observed_at"]).isoformat(),
            "synthetic": True,
            "evidence": [{"sensor_id": row["sensor_id"], "metric": row["metric"]}],
        })
    return signals


def fuse_demo_signals(signals: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for signal in signals:
        key = (str(signal["area_id"]), str(signal["event_category"]).strip().lower())
        grouped.setdefault(key, []).append(signal)

    priority_rank = {"advisory": 0, "review": 1, "high": 2, "critical": 3}
    alerts = []
    for index, ((area_id, category), sources) in enumerate(sorted(grouped.items()), start=1):
        decisions = [
            evaluate_signal(
                category=category,
                source=signal["source"],
                confidence=signal.get("confidence"),
                verified=bool(signal.get("verified", False)),
            )
            for signal in sources
        ]
        priority = max((decision.priority for decision in decisions), key=priority_rank.__getitem__)
        alerts.append({
            "id": f"demo-alert-{index}",
            "area_id": area_id,
            "event_category": category,
            "priority": priority,
            "status": "verified" if any(signal.get("verified") for signal in sources) else "pending_verification",
            "sources": list(dict.fromkeys(signal["source"] for signal in sources)),
            "source_signals": sources,
            "synthetic": all(signal.get("synthetic", False) for signal in sources),
            "explanation": " ".join(dict.fromkeys(
                [signal["explanation"] for signal in sources]
                + [decision.reason for decision in decisions]
            )),
            "recommendation": " ".join(dict.fromkeys(decision.recommendation for decision in decisions)),
            "notes": [],
        })
    return alerts


def transition_demo_alert(alert: dict, action: str, note: str) -> dict:
    transitions = {
        ("pending_verification", "verify"): "verified",
        ("pending_verification", "dismiss"): "dismissed",
        ("verified", "assign"): "action_assigned",
        ("action_assigned", "resolve"): "resolved",
    }
    next_status = transitions.get((alert["status"], action))
    if next_status is None:
        raise ValueError(f"Action {action!r} is not valid for alert status {alert['status']!r}.")
    if not note.strip():
        raise ValueError("A human review note is required.")
    updated = {**alert, "status": next_status, "notes": [*alert.get("notes", []), note.strip()]}
    return updated
