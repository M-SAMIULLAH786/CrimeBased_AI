from pathlib import Path

import joblib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    mean_poisson_deviance,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REQUIRED = {"timestamp", "area_id", "latitude", "longitude"}
FEATURES = ["area_id", "day_of_week", "month", "day_of_year"]


def _feature_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("area", OneHotEncoder(handle_unknown="ignore"), ["area_id"]),
            ("numeric", StandardScaler(), ["day_of_week", "month", "day_of_year"]),
        ]
    )


def _regression_metrics(actual, predicted) -> dict:
    predicted = np.asarray(predicted).clip(min=1e-9)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "mean_poisson_deviance": float(mean_poisson_deviance(actual, predicted)),
        "test_records": int(len(actual)),
    }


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
    data = data[data["area_id"].ne("")]
    if "category" in data.columns:
        data["category"] = data["category"].astype("string").str.strip().str.lower()
        data.loc[data["category"].isna() | data["category"].eq(""), "category"] = "unknown"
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
    data = data.copy()
    if "synthetic" not in data.columns:
        data["synthetic"] = False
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
    actual = test["incident_count"].to_numpy()
    model = Pipeline([
        ("features", _feature_transformer()),
        ("regressor", PoissonRegressor(alpha=0.1, max_iter=500)),
    ])
    model.fit(train[FEATURES], train["incident_count"])
    poisson_metrics = _regression_metrics(actual, model.predict(test[FEATURES]))

    from xgboost import XGBRegressor

    regression_comparisons = {"poisson_regressor": poisson_metrics}
    alternatives = {
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=1,
        ),
        "xgboost_regressor": XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="count:poisson",
            eval_metric="mae",
            tree_method="hist",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        ),
    }
    for name, estimator in alternatives.items():
        candidate = Pipeline([("features", _feature_transformer()), ("regressor", estimator)])
        candidate.fit(train[FEATURES], train["incident_count"])
        regression_comparisons[name] = _regression_metrics(actual, candidate.predict(test[FEATURES]))

    seasonal_means = train.groupby(["area_id", "day_of_week"])["incident_count"].mean()
    global_mean = float(train["incident_count"].mean())
    seasonal_predictions = [
        float(seasonal_means.get((row.area_id, row.day_of_week), global_mean))
        for row in test[["area_id", "day_of_week"]].itertuples(index=False)
    ]
    regression_comparisons["seasonal_naive_weekday_mean"] = _regression_metrics(actual, seasonal_predictions)

    occurrence_target = (train["incident_count"] > 0).astype(int)
    if occurrence_target.nunique() < 2:
        logistic_metrics = {"status": "not_evaluated", "reason": "Training holdout has only one occurrence class."}
    else:
        classifier = Pipeline([
            ("features", _feature_transformer()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        classifier.fit(train[FEATURES], occurrence_target)
        actual_occurrence = (test["incident_count"] > 0).astype(int)
        predicted_occurrence = classifier.predict(test[FEATURES])
        true_negative, false_positive, false_negative, true_positive = confusion_matrix(
            actual_occurrence, predicted_occurrence, labels=[0, 1],
        ).ravel()
        logistic_metrics = {
            "status": "evaluated",
            "task": "daily area incident occurrence (count > 0), not incident count",
            "precision": float(precision_score(actual_occurrence, predicted_occurrence, zero_division=0)),
            "recall": float(recall_score(actual_occurrence, predicted_occurrence, zero_division=0)),
            "f1": float(f1_score(actual_occurrence, predicted_occurrence, zero_division=0)),
            "false_positive_rate": (
                float(false_positive / (false_positive + true_negative))
                if false_positive + true_negative
                else None
            ),
            "confusion_matrix_labels": ["no_incident", "incident"],
            "confusion_matrix": [[int(true_negative), int(false_positive)], [int(false_negative), int(true_positive)]],
            "test_records": int(len(test)),
        }
    metrics = {
        "mae": poisson_metrics["mae"],
        "rmse": poisson_metrics["rmse"],
        "test_records": int(len(test)),
        "train_records": int(len(train)),
        "test_start": test["date"].min().isoformat(),
        "test_end": test["date"].max().isoformat(),
        "target": "daily area-level incident count",
        "regression_comparisons": regression_comparisons,
        "occurrence_classifier": {
            "logistic_regression": logistic_metrics,
            "warning": "Occurrence classification is a different target from count regression.",
        },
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


def load_model(model_path: str | Path) -> Pipeline:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model does not exist: {path}")
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise ValueError("Saved historical model has an unexpected format.")
    return model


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
