"""Validate and grid a locally supplied, licensed public incident CSV.

No network access or automatic dataset download is performed by this script.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"timestamp", "lat", "lon", "category"}


def load_public_incidents(
    path: str | Path,
    *,
    bounds: tuple[float, float, float, float],
    cell_size_km: float = 1.0,
    frequency: str = "D",
) -> pd.DataFrame:
    """Return event rows assigned to fixed area cells, with no person-level fields.

    bounds are (south, west, north, east). frequency is hourly ('h') or daily ('D').
    Missing timestamps/coordinates and invalid coordinates are dropped; missing
    categories are retained as 'unknown' so their reporting volume is visible.
    """
    south, west, north, east = bounds
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise ValueError("Study bounds must be ordered valid latitude/longitude limits.")
    if not math.isfinite(cell_size_km) or cell_size_km <= 0:
        raise ValueError("cell_size_km must be a positive finite number.")
    if frequency not in {"h", "D"}:
        raise ValueError("frequency must be 'h' (hourly) or 'D' (daily).")

    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required public incident columns: {', '.join(sorted(missing))}")

    # Explicitly project only the permitted event/area fields. Other CSV columns,
    # including possible names, addresses, or person identifiers, are discarded.
    frame = frame[["timestamp", "lat", "lon", "category"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame["lat"] = pd.to_numeric(frame["lat"], errors="coerce")
    frame["lon"] = pd.to_numeric(frame["lon"], errors="coerce")
    frame["category"] = frame["category"].astype("string").str.strip().str.lower()
    frame.loc[frame["category"].isna() | frame["category"].eq(""), "category"] = "unknown"
    frame = frame.dropna(subset=["timestamp", "lat", "lon"])
    frame = frame[frame["lat"].between(-90, 90) & frame["lon"].between(-180, 180)]
    frame = frame[
        frame["lat"].between(south, north)
        & frame["lon"].between(west, east)
    ]
    frame = frame.drop_duplicates(subset=["timestamp", "lat", "lon", "category"])
    if frame.empty:
        raise ValueError("No valid incident rows remain inside the configured study area.")

    # Approximate fixed-size cells; longitude width is corrected at the study area's
    # midpoint. This fallback is deterministic and does not require H3.
    lat_step = cell_size_km / 111.0
    mid_lat = math.radians((south + north) / 2.0)
    lon_step = cell_size_km / max(111.0 * abs(math.cos(mid_lat)), 1e-6)
    lat_index = ((frame["lat"] - south) / lat_step).astype(int)
    lon_index = ((frame["lon"] - west) / lon_step).astype(int)
    frame["area_id"] = "grid_" + lat_index.astype(str) + "_" + lon_index.astype(str)
    frame["latitude"] = south + (lat_index + 0.5) * lat_step
    frame["longitude"] = west + (lon_index + 0.5) * lon_step
    frame["timestamp"] = frame["timestamp"].dt.floor(frequency)
    frame["synthetic"] = False
    return frame[["timestamp", "area_id", "latitude", "longitude", "category", "synthetic"]].sort_values(
        ["timestamp", "area_id", "category"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and grid a local public incident CSV.")
    parser.add_argument("--input", required=True, help="Local CSV under data/raw/; never downloaded automatically.")
    parser.add_argument("--output", default="data/processed/area_incidents.csv")
    parser.add_argument("--bounds", nargs=4, type=float, required=True, metavar=("SOUTH", "WEST", "NORTH", "EAST"))
    parser.add_argument("--cell-size-km", type=float, default=1.0)
    parser.add_argument("--frequency", choices=["h", "D"], default="D")
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_file():
        parser.error(f"Input file does not exist: {source}")
    result = load_public_incidents(
        source,
        bounds=tuple(args.bounds),
        cell_size_km=args.cell_size_km,
        frequency=args.frequency,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    print(f"Saved {len(result)} validated event rows to {destination}")
    print("Rows are area/time aggregates inputs; no person-level fields are retained.")


if __name__ == "__main__":
    main()
