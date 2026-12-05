from datetime import datetime, timezone
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=256)


class IncidentCreate(BaseModel):
    category: str = Field(min_length=2, max_length=80)
    description: str = Field(default="", max_length=2000)
    area_id: str = Field(min_length=1, max_length=100)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    occurred_at: datetime
    synthetic: bool = False

    @field_validator("occurred_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


class SensorCreate(BaseModel):
    sensor_id: str = Field(min_length=1, max_length=100)
    area_id: str = Field(min_length=1, max_length=100)
    metric: str = Field(min_length=1, max_length=80)
    value: float
    unit: str = Field(default="", max_length=32)
    observed_at: datetime | None = None


class CameraCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    stream_url: str = Field(min_length=1, max_length=2048)
    area_id: str = Field(min_length=1, max_length=100)
    authorized: bool
    enabled_categories: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("stream_url")
    @classmethod
    def restrict_stream_scheme(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"rtsp", "rtsps", "http", "https", "file"}:
            raise ValueError("Stream URL must use a supported explicit scheme.")
        if parsed.scheme != "file" and not parsed.hostname:
            raise ValueError("Network stream URL must include a host.")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Do not embed credentials in camera URLs.")
        return value


class AlertSignal(BaseModel):
    event_category: str = Field(min_length=2, max_length=80)
    area_id: str = Field(min_length=1, max_length=100)
    source: Literal["sensor", "incident_report", "camera", "emergency_report", "historical_advisory"]
    confidence: float | None = Field(default=None, ge=0, le=1)
    verified: bool = False
    evidence: list[dict] = Field(default_factory=list, max_length=20)
    explanation: str = Field(min_length=3, max_length=1000)
    observed_at: datetime | None = None


class VerifyAlert(BaseModel):
    decision: Literal["verified", "dismissed"]
    note: str = Field(min_length=3, max_length=1000)


class ResolveAlert(BaseModel):
    resolution_note: str = Field(min_length=3, max_length=1000)


class AssignAction(BaseModel):
    action: str = Field(min_length=3, max_length=1000)


class PredictionRequest(BaseModel):
    area_id: str = Field(min_length=1, max_length=100)
    forecast_for: datetime | None = None
