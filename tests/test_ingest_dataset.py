import pandas as pd
import pytest

from scripts.ingest_dataset import load_public_incidents


def test_public_incident_ingestion_validates_filters_deduplicates_and_drops_extra_fields(tmp_path):
    source = tmp_path / "public.csv"
    pd.DataFrame([
        {"timestamp": "2025-01-01T10:25:00Z", "lat": 31.5, "lon": 74.3, "category": "THEFT", "person_name": "must not persist"},
        {"timestamp": "2025-01-01T10:25:00Z", "lat": 31.5, "lon": 74.3, "category": "THEFT", "person_name": "duplicate"},
        {"timestamp": "2025-01-01T11:00:00Z", "lat": 32.5, "lon": 74.3, "category": "theft"},
        {"timestamp": "bad-date", "lat": 31.5, "lon": 74.3, "category": "theft"},
        {"timestamp": "2025-01-01T12:00:00Z", "lat": 31.5, "lon": 74.3, "category": None},
    ]).to_csv(source, index=False)

    result = load_public_incidents(
        source, bounds=(31.0, 74.0, 32.0, 75.0), cell_size_km=1.0, frequency="D"
    )

    assert len(result) == 2
    assert set(result.columns) == {"timestamp", "area_id", "latitude", "longitude", "category", "synthetic"}
    assert result["synthetic"].eq(False).all()
    assert "person_name" not in result.columns
    assert "unknown" in set(result["category"])
    assert result["timestamp"].dt.hour.eq(0).all()


def test_public_incident_ingestion_rejects_missing_schema_and_invalid_bounds(tmp_path):
    source = tmp_path / "bad.csv"
    pd.DataFrame([{"timestamp": "2025-01-01"}]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Missing required"):
        load_public_incidents(source, bounds=(31, 74, 32, 75))
    pd.DataFrame([{"timestamp": "2025-01-01", "lat": 31.5, "lon": 74.3, "category": "theft"}]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Study bounds"):
        load_public_incidents(source, bounds=(32, 74, 31, 75))


def test_public_incident_ingestion_rejects_empty_study_area(tmp_path):
    source = tmp_path / "outside.csv"
    pd.DataFrame([{"timestamp": "2025-01-01", "lat": 40, "lon": 70, "category": "theft"}]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="inside the configured study area"):
        load_public_incidents(source, bounds=(31, 74, 32, 75))
