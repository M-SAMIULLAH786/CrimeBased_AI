from __future__ import annotations

import pandas as pd


def build_scenario_comparison(
    incidents: pd.DataFrame,
    *,
    area_id: str,
    lookback_days: int = 14,
    change_pct: float = 0,
    projection_days: int = 7,
) -> dict:
    """Apply a user-selected percentage to a historical daily average.

    This is a deterministic what-if calculation, not a predictive model.
    The input is expected to contain timestamp and area_id columns.
    """
    required = {"timestamp", "area_id"}
    missing = required - set(incidents.columns)
    if missing:
        raise ValueError(f"Incident data is missing columns: {', '.join(sorted(missing))}")
    if not 1 <= int(lookback_days) <= 365:
        raise ValueError("lookback_days must be between 1 and 365")
    if not 1 <= int(projection_days) <= 90:
        raise ValueError("projection_days must be between 1 and 90")
    if not -100 <= float(change_pct) <= 1000:
        raise ValueError("change_pct must be between -100 and 1000")

    frame = incidents.loc[incidents["area_id"] == area_id].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"])
    if frame.empty:
        baseline_records = 0
        daily_average = 0.0
    else:
        last_day = frame["timestamp"].max().normalize()
        first_day = last_day - pd.Timedelta(days=int(lookback_days) - 1)
        baseline = frame[frame["timestamp"] >= first_day]
        baseline_records = int(len(baseline))
        # Divide by the full requested window so quiet days remain represented.
        daily_average = baseline_records / float(lookback_days)

    scenario_daily = max(0.0, daily_average * (1.0 + float(change_pct) / 100.0))
    return {
        "lookback_days": int(lookback_days),
        "projection_days": int(projection_days),
        "baseline_records": baseline_records,
        "baseline_daily_average": round(daily_average, 4),
        "change_pct": float(change_pct),
        "scenario_daily_average": round(scenario_daily, 4),
        "scenario_total": round(scenario_daily * int(projection_days), 2),
        "baseline_total_for_projection": round(daily_average * int(projection_days), 2),
    }
