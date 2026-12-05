from pathlib import Path

import joblib
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED = {"timestamp", "area_id", "latitude", "longitude"}
FEATURES = ["area_id", "day_of_week", "month", "day_of_year"]


def load_incidents(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"Missing required incident columns: {', '.join(sorted(missing))}")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data["area_id"] = data["area_id"].astype("string").str.strip()
    data = data.dropna(subset=["timestamp", "latitude", "longitude", "area_id"])
    if "synthetic" in data.columns:
        data["synthetic"] = data["synthetic"].fillna(False).astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes", "synthetic"}
        )
    else:
        data["synthetic"] = False
    duplicate_columns = ["timestamp", "area_id", "latitude", "longitude"]
    if "category" in data.columns:
        duplicate_columns.append("category")
    data = data.drop_duplicates(subset=duplicate_columns)
    data = data[data["latitude"].between(-90, 90) & data["longitude"].between(-180, 180)]
    if data.empty:
        raise ValueError("No valid incident rows remain after validation.")
    data["date"] = data["timestamp"].dt.floor("D")
    return data.sort_values("timestamp")


def daily_area_counts(data: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "area_id", "latitude", "longitude"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns for daily aggregation: {', '.join(sorted(missing))}")
    data = data.copy()
    if "date" not in data:
        data["date"] = pd.to_datetime(data["timestamp"], utc=True).dt.floor("D")
    observed = (
        data.groupby(["area_id", "date"], as_index=False)
        .agg(incident_count=("area_id", "size"), latitude=("latitude", "median"), longitude=("longitude", "median"))
    )
    area_coordinates = data.groupby("area_id")[["latitude", "longitude"]].median()
    all_dates = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
    panel = pd.MultiIndex.from_product(
        [sorted(data["area_id"].unique()), all_dates],
        names=["area_id", "date"],
    )
    grouped = observed.set_index(["area_id", "date"]).reindex(panel).rename_axis(["area_id", "date"]).reset_index()
    grouped["incident_count"] = grouped["incident_count"].fillna(0).astype(int)
    grouped["latitude"] = grouped["area_id"].map(area_coordinates["latitude"])
    grouped["longitude"] = grouped["area_id"].map(area_coordinates["longitude"])
    grouped["day_of_week"] = grouped["date"].dt.dayofweek
    grouped["month"] = grouped["date"].dt.month
    grouped["day_of_year"] = grouped["date"].dt.dayofyear
    return grouped.sort_values("date").reset_index(drop=True)


def train_evaluate(data: pd.DataFrame) -> tuple[Pipeline, dict]:
    daily = daily_area_counts(data)
    if daily["date"].nunique() < 5 or len(daily) < 10:
        raise ValueError("At least five distinct days and ten area-day records are required.")
    dates = sorted(daily["date"].unique())
    split_date_index = max(1, int(len(dates) * 0.8)) - 1
    split_date = dates[split_date_index]
    train = daily[daily["date"] <= split_date]
    test = daily[daily["date"] > split_date]
    if test.empty:
        raise ValueError("Chronological holdout is empty; provide more observations.")
    features = ColumnTransformer(
        [
            ("area", OneHotEncoder(handle_unknown="ignore"), ["area_id"]),
            ("numeric", StandardScaler(), ["day_of_week", "month", "day_of_year"]),
        ]
    )
    model = Pipeline([("features", features), ("regressor", PoissonRegressor(alpha=0.1, max_iter=500))])
    model.fit(train[FEATURES], train["incident_count"])
    predicted = model.predict(test[FEATURES]).clip(min=0)
    actual = test["incident_count"].to_numpy()
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(mean_squared_error(actual, predicted) ** 0.5)
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "test_records": int(len(test)),
        "train_records": int(len(train)),
        "test_start": test["date"].min().isoformat(),
        "test_end": test["date"].max().isoformat(),
        "target": "daily area-level incident count",
        "training_data_synthetic": bool(data["synthetic"].any()),
        "synthetic_records": int(data["synthetic"].sum()),
        "coverage_assumption": "Zero-count area-days assume complete reporting coverage for the full input date range.",
        "split": "chronological 80/20 by distinct dates; no date overlaps between train and test",
        "warning": "Metrics apply only to the supplied dataset and are not a validated operational safety estimate.",
    }
    return model, metrics


def save_model(model: Pipeline, output_dir: str | Path, metrics: dict) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination / "poisson_area_model.joblib")
    with (destination / "evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def predict_area(model: Pipeline, area_id: str, forecast_for) -> float:
    when = pd.Timestamp(forecast_for)
    if when.tzinfo is None:
        when = when.tz_localize("UTC")
    features = pd.DataFrame(
        [{
            "area_id": area_id,
            "day_of_week": when.dayofweek,
            "month": when.month,
            "day_of_year": when.dayofyear,
        }]
    )
    return float(max(0.0, model.predict(features)[0]))
