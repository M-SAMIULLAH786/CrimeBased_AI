from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.historical import daily_area_counts, load_incidents, train_evaluate


def test_csv_cleaning_and_chronological_evaluation(tmp_path):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for day in range(20):
        for repeat in range(2):
            rows.append({
                "timestamp": (start + timedelta(days=day, hours=repeat)).isoformat(),
                "area_id": "area-a", "latitude": 10.0, "longitude": 20.0,
                "synthetic": True,
            })
    path = tmp_path / "input.csv"
    pd.DataFrame(rows + [rows[0]]).to_csv(path, index=False)
    data = load_incidents(path)
    assert len(data) == 40
    _, metrics = train_evaluate(data)
    assert metrics["test_records"] > 0
    assert "no date overlaps" in metrics["split"]
    assert metrics["mae"] >= 0
    assert metrics["training_data_synthetic"] is True
    assert metrics["synthetic_records"] == 40
    assert set(metrics["regression_comparisons"]) == {
        "poisson_regressor",
        "random_forest_regressor",
        "xgboost_regressor",
        "seasonal_naive_weekday_mean",
    }
    assert metrics["occurrence_classifier"]["logistic_regression"]["status"] == "not_evaluated"


def test_missing_fields_are_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame([{"timestamp": "2025-01-01"}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required"):
        load_incidents(path)


def test_daily_aggregation_includes_zero_count_days():
    rows = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-03T00:00:00Z"], utc=True),
        "area_id": ["area-a", "area-a"],
        "latitude": [10.0, 10.0],
        "longitude": [20.0, 20.0],
    })
    daily = daily_area_counts(rows)
    assert daily["incident_count"].tolist() == [1, 0, 1]


def test_logistic_occurrence_baseline_reports_classification_metrics():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for day in range(20):
        if day % 2 == 0:
            rows.append({
                "timestamp": (start + timedelta(days=day)).isoformat(),
                "area_id": "area-a",
                "latitude": 10.0,
                "longitude": 20.0,
            })
    _, metrics = train_evaluate(pd.DataFrame(rows))
    logistic = metrics["occurrence_classifier"]["logistic_regression"]
    assert logistic["status"] == "evaluated"
    assert logistic["task"].startswith("daily area incident occurrence")
    assert 0 <= logistic["false_positive_rate"] <= 1
    assert sum(map(sum, logistic["confusion_matrix"])) == logistic["test_records"]
