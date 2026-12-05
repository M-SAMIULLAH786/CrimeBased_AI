import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def generate(output: str, days: int = 180, seed: int = 42):
    if days < 10:
        raise ValueError("Generate at least 10 days for a chronological model holdout.")
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    areas = [
        ("synthetic-area-north", 41.90, -87.70),
        ("synthetic-area-central", 41.88, -87.63),
        ("synthetic-area-south", 41.82, -87.65),
    ]
    rows = []
    for day in range(days):
        for area_index, (area_id, lat, lon) in enumerate(areas):
            count = rng.poisson(1.2 + area_index * 0.2 + (0.25 if day % 7 == 4 else 0))
            for _ in range(count):
                timestamp = start + timedelta(days=day, minutes=int(rng.integers(0, 1440)))
                rows.append({
                    "timestamp": timestamp.isoformat(),
                    "area_id": area_id,
                    "latitude": lat + float(rng.normal(0, 0.002)),
                    "longitude": lon + float(rng.normal(0, 0.002)),
                    "category": str(rng.choice(["theft", "traffic", "property"])),
                    "synthetic": True,
                })
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {len(rows)} explicitly synthetic records to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic/incidents.csv")
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.days, args.seed)
