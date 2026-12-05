import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select

from backend.database import Base, SessionLocal, engine
from backend.models import Area, Incident
from src.historical import load_incidents


def _is_synthetic(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "synthetic"}


def main():
    parser = argparse.ArgumentParser(description="Import validated incident CSV fields into the configured database.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Mark all imported rows as synthetic.")
    args = parser.parse_args()
    frame = load_incidents(args.input)
    Base.metadata.create_all(engine)
    imported = 0
    with SessionLocal() as db:
        for area_id, area_rows in frame.groupby("area_id"):
            area = db.scalar(select(Area).where(Area.area_id == str(area_id)))
            latitude = float(area_rows["latitude"].median())
            longitude = float(area_rows["longitude"].median())
            if area is None:
                db.add(Area(area_id=str(area_id), latitude=latitude, longitude=longitude))
            else:
                area.latitude = latitude
                area.longitude = longitude
        db.flush()
        for row in frame.itertuples(index=False):
            category = str(getattr(row, "category", "unspecified"))
            synthetic = args.synthetic or _is_synthetic(getattr(row, "synthetic", False))
            occurred_at = row.timestamp.to_pydatetime()
            exists = db.scalar(select(Incident.id).where(
                Incident.category == category[:80],
                Incident.area_id == str(row.area_id),
                Incident.latitude == float(row.latitude),
                Incident.longitude == float(row.longitude),
                Incident.occurred_at == occurred_at,
                Incident.synthetic == synthetic,
            ))
            if exists is not None:
                continue
            db.add(Incident(
                category=category[:80],
                description="Imported from a validated CSV; source metadata must be documented separately.",
                area_id=str(row.area_id),
                latitude=float(row.latitude),
                longitude=float(row.longitude),
                occurred_at=occurred_at,
                synthetic=synthetic,
                verification_status="unverified",
            ))
            imported += 1
        db.commit()
    print(f"Imported {imported} rows; synthetic rows retain an explicit synthetic flag.")


if __name__ == "__main__":
    main()
