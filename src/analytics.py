from __future__ import annotations

import pandas as pd


def filter_incidents(
    incidents: pd.DataFrame,
    *,
    area_id: str | None = None,
    category: str | None = None,
    start_date=None,
    end_date=None,
) -> pd.DataFrame:
    """Return a copy filtered by area, category and inclusive UTC calendar dates."""
    required = {"timestamp", "area_id", "category"}
    missing = required - set(incidents.columns)
    if missing:
        raise ValueError(f"Incident data is missing columns: {', '.join(sorted(missing))}")
    frame = incidents.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"])
    if area_id and area_id != "All":
        frame = frame[frame["area_id"] == area_id]
    if category and category != "All":
        frame = frame[frame["category"] == category]
    if start_date is not None:
        start = pd.Timestamp(start_date, tz="UTC") if pd.Timestamp(start_date).tzinfo is None else pd.Timestamp(start_date).tz_convert("UTC")
        frame = frame[frame["timestamp"] >= start.normalize()]
    if end_date is not None:
        end = pd.Timestamp(end_date, tz="UTC") if pd.Timestamp(end_date).tzinfo is None else pd.Timestamp(end_date).tz_convert("UTC")
        frame = frame[frame["timestamp"] < end.normalize() + pd.Timedelta(days=1)]
    return frame.sort_values("timestamp").reset_index(drop=True)


def incident_quality_report(incidents: pd.DataFrame) -> dict:
    """Summarize basic schema and provenance checks without inferring real-world validity."""
    required = ["timestamp", "area_id", "category", "latitude", "longitude", "synthetic"]
    missing_columns = [column for column in required if column not in incidents.columns]
    report = {
        "rows": int(len(incidents)),
        "missing_columns": missing_columns,
        "missing_timestamps": None,
        "invalid_coordinates": None,
        "synthetic_rows": None,
        "non_synthetic_rows": None,
    }
    if missing_columns:
        return report
    timestamps = pd.to_datetime(incidents["timestamp"], utc=True, errors="coerce")
    latitude = pd.to_numeric(incidents["latitude"], errors="coerce")
    longitude = pd.to_numeric(incidents["longitude"], errors="coerce")
    valid_coordinates = latitude.between(-90, 90) & longitude.between(-180, 180)
    report.update({
        "missing_timestamps": int(timestamps.isna().sum()),
        "invalid_coordinates": int((~valid_coordinates).sum()),
        "synthetic_rows": int(incidents["synthetic"].fillna(False).astype(bool).sum()),
        "non_synthetic_rows": int((~incidents["synthetic"].fillna(False).astype(bool)).sum()),
    })
    return report
