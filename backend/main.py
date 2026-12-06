import json
import logging
import os
import secrets
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc, func, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import (
    Alert, Area, AuditLog, Camera, CameraEvent, Incident, ModelEvaluation,
    ModelRegistry, Prediction, ResponseAction, Role, SensorReading, User, utc_now,
)
from backend.schemas import (
    AlertSignal, AssignAction, CameraCreate, IncidentCreate, LoginRequest, PredictionRequest,
    ResolveAlert, SensorCreate, VerifyAlert,
)
from backend.security import get_current_user, issue_token, require_operator, verify_password
from src.anomaly import detect_anomaly
from src.fusion import evaluate_signal
from src.vision import VideoInspectionError, inspect_video

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        for name in ("admin", "operator", "analyst", "viewer"):
            if db.scalar(select(Role).where(Role.name == name)) is None:
                db.add(Role(name=name))
        db.commit()
        username = os.getenv("ADMIN_USERNAME", "admin").strip()
        if not username:
            raise RuntimeError("ADMIN_USERNAME must not be empty.")
        if db.scalar(select(User).where(User.username == username)) is None:
            password = os.getenv("ADMIN_PASSWORD")
            if not password:
                password = secrets.token_urlsafe(24)
                logger.warning(
                    "Generated initial administrator credentials: username=%s password=%s. "
                    "Save the password and configure ADMIN_PASSWORD before restarting.",
                    username,
                    password,
                )
            from backend.security import create_user

            create_user(db, username, password, "admin")
        if db.scalar(select(ModelRegistry).where(ModelRegistry.name == "area-poisson")) is None:
            db.add(ModelRegistry(
                name="area-poisson", version="untrained", model_type="PoissonRegressor",
                status="unavailable", limitations="Train on a validated local dataset; not a person-level or operational risk model.",
            ))
        if db.scalar(select(ModelRegistry).where(ModelRegistry.name == "video-events")) is None:
            db.add(ModelRegistry(
                name="video-events", version="none", model_type="event detector",
                status="unavailable", limitations="No validated event-specific weights are installed; video inspection does not detect events.",
            ))
        db.commit()
    yield


app = FastAPI(
    title="SafeGuard AI API",
    version="0.1.0",
    description="Area-level analytics and human-reviewed safety alerts.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "SAFEGUARD_CORS_ORIGINS",
            "http://localhost:8501,http://127.0.0.1:8501",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


def _audit(db: Session, user: User | None, action: str, resource_type: str, resource_id: str = "", details=None):
    db.add(AuditLog(
        user_id=user.id if user else None,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details=details or {},
    ))


def _json_alert(alert: Alert) -> dict:
    return {
        "id": alert.id,
        "event_category": alert.event_category,
        "area_id": alert.area_id,
        "priority": alert.priority,
        "status": alert.status,
        "source": alert.source,
        "evidence": alert.evidence,
        "confidence": alert.confidence,
        "explanation": alert.explanation,
        "recommendation": alert.recommendation,
        "created_at": alert.created_at.isoformat(),
        "updated_at": alert.updated_at.isoformat(),
    }


def _create_alert(db: Session, signal: AlertSignal, user: User | None) -> Alert | None:
    decision = evaluate_signal(
        category=signal.event_category,
        source=signal.source,
        confidence=signal.confidence,
        verified=signal.verified,
    )
    cutoff = utc_now().timestamp() - 300
    recent = db.scalars(
        select(Alert).where(
            Alert.area_id == signal.area_id,
            Alert.event_category == signal.event_category,
            Alert.status.not_in(["dismissed", "resolved"]),
        ).order_by(desc(Alert.created_at)).limit(20)
    ).all()
    duplicate = next((item for item in recent if item.created_at.timestamp() >= cutoff), None)
    if duplicate is not None:
        if signal.verified:
            duplicate.status = "verified"
            duplicate.verified_by = user.id if user else None
            duplicate.priority = "critical" if (
                signal.event_category.lower() in {"fire", "emergency", "road_collision"}
                or signal.source == "emergency_report"
            ) else "high"
            duplicate.evidence = [*duplicate.evidence, *signal.evidence]
            duplicate.explanation += f" Verified corroboration from {signal.source}: {signal.explanation}"
            _audit(db, user, "alert.verified_corroboration", "alert", str(duplicate.id), {"source": signal.source})
            return duplicate
        return None
    alert = Alert(
        event_category=signal.event_category,
        area_id=signal.area_id,
        priority=decision.priority,
        status="verified" if signal.verified else "pending_verification",
        source=signal.source,
        evidence=signal.evidence,
        confidence=signal.confidence,
        explanation=f"{signal.explanation} {decision.reason}",
        recommendation=decision.recommendation,
        verified_by=user.id if signal.verified and user else None,
    )
    db.add(alert)
    db.flush()
    _audit(db, user, "alert.created", "alert", str(alert.id), {"source": signal.source})
    return alert


@app.get("/api/health")
def health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.exception("Database health check failed.")
        raise HTTPException(status_code=503, detail="Database connection unavailable.") from exc
    return {"status": "ok", "database": engine.dialect.name, "vision_detector": "unavailable"}


@app.post("/api/auth/token")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == payload.username))
    if user is None or not user.active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return {"access_token": issue_token(user.id), "token_type": "bearer"}


@app.get("/api/incidents")
def list_incidents(limit: int = 100, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    limit = min(max(limit, 1), 500)
    rows = db.scalars(select(Incident).order_by(desc(Incident.occurred_at)).limit(limit)).all()
    return [{
        "id": item.id, "category": item.category, "description": item.description,
        "area_id": item.area_id, "latitude": item.latitude, "longitude": item.longitude,
        "occurred_at": item.occurred_at.isoformat(), "synthetic": item.synthetic,
        "verification_status": item.verification_status,
    } for item in rows]


@app.post("/api/incidents", status_code=201)
def create_incident(payload: IncidentCreate, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    row = Incident(**payload.model_dump(), reporter_id=user.id)
    db.add(row)
    db.flush()
    if payload.latitude is not None and payload.longitude is not None:
        area = db.scalar(select(Area).where(Area.area_id == payload.area_id))
        if area is None:
            db.add(Area(area_id=payload.area_id, latitude=payload.latitude, longitude=payload.longitude))
    _audit(db, user, "incident.created", "incident", str(row.id), {"synthetic": payload.synthetic})
    db.commit()
    db.refresh(row)
    return {"id": row.id, "area_id": row.area_id, "verification_status": row.verification_status}


@app.get("/api/predictions")
def list_predictions(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    rows = db.scalars(select(Prediction).order_by(desc(Prediction.created_at)).limit(100)).all()
    return [{
        "id": row.id, "area_id": row.area_id, "forecast_for": row.forecast_for.isoformat(),
        "estimated_incidents": row.estimated_incidents, "model_name": row.model_name,
        "explanation": row.explanation, "synthetic": row.synthetic,
    } for row in rows]


@app.post("/api/predict")
def predict(payload: PredictionRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    model_path = Path(os.getenv("SAFEGUARD_HISTORICAL_MODEL", "models/historical/poisson_area_model.joblib"))
    if not model_path.is_file():
        raise HTTPException(status_code=503, detail="No trained historical model is installed. Train on a validated local dataset first.")
    metrics_path = model_path.with_name("evaluation.json")
    try:
        with metrics_path.open(encoding="utf-8") as file:
            training_metrics = json.load(file)
        if not isinstance(training_metrics, dict):
            raise ValueError("Training evaluation metadata is invalid.")
        if not isinstance(training_metrics.get("training_data_synthetic"), bool):
            raise ValueError("Training data provenance is unavailable.")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model evaluation/provenance metadata is unavailable: {type(exc).__name__}.",
        ) from exc
    area = db.scalar(select(Area).where(Area.area_id == payload.area_id))
    if area is None:
        raise HTTPException(status_code=422, detail="Area metadata is unavailable; add a validated area first.")
    from src.historical import predict_area
    import joblib
    forecast = payload.forecast_for or utc_now()
    try:
        estimate = predict_area(joblib.load(model_path), payload.area_id, forecast)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=f"Model inference failed: {exc}") from exc
    row = Prediction(
        area_id=payload.area_id, forecast_for=forecast, estimated_incidents=estimate,
        model_name="area-poisson", explanation="Area/day count estimate from the installed model; no individual-level inference.",
        synthetic=bool(training_metrics["training_data_synthetic"]),
    )
    db.add(row)
    db.flush()
    _audit(db, user, "prediction.created", "prediction", str(row.id))
    db.commit()
    return {"id": row.id, "area_id": row.area_id, "forecast_for": row.forecast_for.isoformat(),
            "estimated_incidents": estimate, "model_name": row.model_name, "synthetic": row.synthetic,
            "explanation": row.explanation}


@app.post("/api/video/analyze")
async def analyze_video(file: UploadFile = File(...), user: User = Depends(require_operator), db: Session = Depends(get_db)):
    analysis = await _inspect_uploaded_video(file)
    _audit(
        db, user, "video.motion_summary.created", "video",
        details={"bytes": analysis["bytes_processed"], "frames_read": analysis["frames_read"]},
    )
    db.commit()
    return analysis


async def _inspect_uploaded_video(file: UploadFile) -> dict:
    temp_path = None
    try:
        suffix = Path(file.filename or "").suffix.lower()
        allowed = {
            extension.strip().lower()
            for extension in os.getenv("SAFEGUARD_ALLOWED_VIDEO_SUFFIXES", ".mp4,.avi,.mov,.mkv").split(",")
        }
        if suffix not in allowed:
            raise HTTPException(status_code=415, detail="Unsupported video file suffix.")
        max_bytes = int(os.getenv("SAFEGUARD_MAX_VIDEO_BYTES", str(100 * 1024 * 1024)))
        max_frames = int(os.getenv("SAFEGUARD_MAX_VIDEO_FRAMES", "10000"))
        size = 0
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temp_path = temporary.name
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail="Video exceeds configured upload size limit.")
                temporary.write(chunk)
        try:
            analysis = inspect_video(temp_path, max_decoded_frames=max_frames)
        except VideoInspectionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            **analysis,
            "filename": Path(file.filename or "upload").name,
            "bytes_processed": size,
            "retained": False,
        }
    finally:
        await file.close()
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.get("/api/cameras")
def list_cameras(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return [{
        "id": row.id, "name": row.name, "area_id": row.area_id,
        "authorized": row.authorized, "status": row.status,
        "enabled_categories": row.enabled_categories,
        "stream_url_configured": bool(row.stream_url),
        "note": "Configuration only; this prototype does not connect to camera streams.",
    } for row in db.scalars(select(Camera).order_by(Camera.name)).all()]


@app.post("/api/cameras", status_code=201)
def create_camera(payload: CameraCreate, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    if not payload.authorized:
        raise HTTPException(status_code=400, detail="Operator must explicitly confirm camera authorization.")
    camera = Camera(**payload.model_dump(), status="configured_not_connected")
    db.add(camera)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Camera name already exists.") from exc
    _audit(db, user, "camera.configured", "camera", str(camera.id), {"authorized": True})
    db.commit()
    return {"id": camera.id, "name": camera.name, "status": camera.status}


@app.post("/api/cameras/{camera_id}/analyze")
async def analyze_camera_clip(
    camera_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(require_operator),
):
    camera = db.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera configuration not found.")
    if not camera.authorized:
        raise HTTPException(status_code=403, detail="Camera must be explicitly authorized before processing its clip.")
    analysis = await _inspect_uploaded_video(file)
    event = CameraEvent(
        camera_id=camera.id,
        event_type="uploaded_clip_motion_summary",
        details={
            "analysis_mode": "offline_uploaded_clip",
            "safety_inference": "none",
            "observations": analysis["observations"],
            "frames_read": analysis["frames_read"],
            "sampled_frames": analysis["sampled_frames"],
            "truncated": analysis["truncated"],
        },
    )
    db.add(event)
    db.flush()
    _audit(
        db, user, "camera.uploaded_clip_analyzed", "camera", str(camera.id),
        {"camera_event_id": event.id, "analysis_mode": "offline_uploaded_clip"},
    )
    db.commit()
    return {
        **analysis,
        "camera_id": camera.id,
        "camera_name": camera.name,
        "camera_stream_accessed": False,
        "message": "Uploaded clip processed offline; the configured camera stream was not contacted.",
    }


@app.get("/api/cameras/{camera_id}/events")
def camera_events(
    camera_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if db.get(Camera, camera_id) is None:
        raise HTTPException(status_code=404, detail="Camera configuration not found.")
    rows = db.scalars(
        select(CameraEvent)
        .where(CameraEvent.camera_id == camera_id)
        .order_by(desc(CameraEvent.observed_at))
        .limit(100)
    ).all()
    return [{
        "id": row.id,
        "event_type": row.event_type,
        "observed_at": row.observed_at.isoformat(),
        "details": row.details,
    } for row in rows]


@app.post("/api/sensors", status_code=201)
def add_sensor(payload: SensorCreate, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    result = detect_anomaly(payload.metric, payload.value)
    observed = payload.observed_at or utc_now()
    reading = SensorReading(
        **payload.model_dump(exclude={"observed_at"}),
        observed_at=observed,
        anomaly=result.anomaly,
        explanation=result.explanation,
    )
    db.add(reading)
    alert = None
    if result.anomaly:
        signal = AlertSignal(
            event_category="fire" if result.critical else "equipment_fault",
            area_id=payload.area_id,
            source="sensor",
            confidence=result.score,
            verified=False,
            evidence=[{"sensor_id": payload.sensor_id, "metric": payload.metric, "value": payload.value, "unit": payload.unit}],
            explanation=result.explanation,
            observed_at=observed,
        )
        alert = _create_alert(db, signal, user)
    db.flush()
    _audit(db, user, "sensor.reading.created", "sensor_reading", str(reading.id), {"anomaly": result.anomaly})
    db.commit()
    return {
        "id": reading.id, "anomaly": result.anomaly, "critical_threshold_crossed": result.critical,
        "confidence": result.score, "explanation": result.explanation,
        "alert_id": alert.id if alert else None,
    }


@app.get("/api/sensors")
def list_sensors(limit: int = 100, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    rows = db.scalars(select(SensorReading).order_by(desc(SensorReading.observed_at)).limit(min(max(limit, 1), 500))).all()
    return [{
        "id": row.id, "sensor_id": row.sensor_id, "area_id": row.area_id, "metric": row.metric,
        "value": row.value, "unit": row.unit, "observed_at": row.observed_at.isoformat(),
        "anomaly": row.anomaly, "explanation": row.explanation,
    } for row in rows]


@app.get("/api/alerts")
def list_alerts(status: str | None = None, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    query = select(Alert).order_by(desc(Alert.created_at)).limit(300)
    if status:
        query = query.where(Alert.status == status)
    return [_json_alert(row) for row in db.scalars(query).all()]


@app.post("/api/alerts", status_code=201)
def create_alert(payload: AlertSignal, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    if payload.verified:
        raise HTTPException(status_code=400, detail="Alerts must be verified through the operator verification endpoint.")
    alert = _create_alert(db, payload, user)
    if alert is None:
        db.rollback()
        raise HTTPException(status_code=409, detail="A matching open alert was already recorded recently.")
    db.commit()
    db.refresh(alert)
    return _json_alert(alert)


@app.post("/api/alerts/{alert_id}/verify")
def verify_alert(alert_id: int, payload: VerifyAlert, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if alert.status != "pending_verification":
        raise HTTPException(status_code=409, detail="Alert is no longer awaiting verification.")
    alert.status = payload.decision
    alert.verified_by = user.id if payload.decision == "verified" else None
    if payload.decision == "verified" and (
        alert.event_category.lower() in {"fire", "emergency", "road_collision"}
        or alert.source == "emergency_report"
    ):
        alert.priority = "critical"
    alert.explanation += f" Operator note: {payload.note}"
    _audit(db, user, f"alert.{payload.decision}", "alert", str(alert.id), {"note": payload.note})
    db.commit()
    return _json_alert(alert)


@app.post("/api/alerts/{alert_id}/assign")
def assign_alert(alert_id: int, payload: AssignAction, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if alert.status != "verified":
        raise HTTPException(status_code=409, detail="Only verified alerts can be assigned.")
    action = ResponseAction(alert_id=alert.id, action=payload.action, status="assigned", assigned_to=user.id)
    db.add(action)
    alert.status = "action_assigned"
    alert.assigned_to = user.id
    _audit(db, user, "alert.action_assigned", "alert", str(alert.id), {"action": payload.action})
    db.commit()
    return _json_alert(alert)


@app.post("/api/alerts/{alert_id}/resolve")
def resolve_alert(alert_id: int, payload: ResolveAlert, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    if alert.status != "action_assigned":
        raise HTTPException(status_code=409, detail="Assign a response action before resolving the alert.")
    alert.status = "resolved"
    action = db.scalar(select(ResponseAction).where(
        ResponseAction.alert_id == alert.id,
        ResponseAction.status == "assigned",
    ).order_by(desc(ResponseAction.created_at)))
    if action is None:
        raise HTTPException(status_code=409, detail="No assigned response action was found.")
    action.status = "completed"
    action.completed_at = utc_now()
    action.action += f" Resolution: {payload.resolution_note}"
    _audit(db, user, "alert.resolved", "alert", str(alert.id), {"resolution_note": payload.resolution_note})
    db.commit()
    return _json_alert(alert)


@app.get("/api/dashboard")
def dashboard(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    active_alerts = db.scalar(select(func.count(Alert.id)).where(Alert.status.in_(["pending_verification", "verified"]))) or 0
    incident_count = db.scalar(select(func.count(Incident.id))) or 0
    sensor_anomalies = db.scalar(select(func.count(SensorReading.id)).where(SensorReading.anomaly.is_(True))) or 0
    recent_alerts = db.scalars(select(Alert).order_by(desc(Alert.created_at)).limit(5)).all()
    recent_incidents = db.scalars(select(Incident).order_by(desc(Incident.occurred_at)).limit(5)).all()
    cameras = db.scalars(select(Camera)).all()
    return {
        "incident_count": incident_count,
        "active_alert_count": active_alerts,
        "sensor_anomaly_count": sensor_anomalies,
        "configured_camera_count": len(cameras),
        "connected_camera_count": sum(camera.status == "connected" for camera in cameras),
        "model_health": "No validated video event detector installed.",
        "recent_alerts": [_json_alert(row) for row in recent_alerts],
        "recent_incidents": [{"id": row.id, "category": row.category, "area_id": row.area_id,
                              "occurred_at": row.occurred_at.isoformat(), "synthetic": row.synthetic}
                             for row in recent_incidents],
    }


@app.get("/api/models/status")
def models_status(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    model_file = Path(os.getenv("SAFEGUARD_HISTORICAL_MODEL", "models/historical/poisson_area_model.joblib"))
    metrics_path = model_file.with_name("evaluation.json")
    metrics = None
    evaluation_error = None
    if metrics_path.is_file():
        try:
            with metrics_path.open(encoding="utf-8") as file:
                metrics = json.load(file)
            if not isinstance(metrics, dict):
                raise ValueError("Invalid metadata format.")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            evaluation_error = f"Saved evaluation metrics could not be loaded: {type(exc).__name__}."
            metrics = None
    model_available = (
        model_file.is_file()
        and isinstance(metrics, dict)
        and isinstance(metrics.get("training_data_synthetic"), bool)
    )
    rows = db.scalars(select(ModelRegistry)).all()
    result = [{
        "name": row.name, "version": row.version, "model_type": row.model_type,
        "status": "available" if row.name == "area-poisson" and model_available else row.status,
        "limitations": row.limitations,
    } for row in rows]
    evaluations = db.scalars(select(ModelEvaluation).order_by(desc(ModelEvaluation.evaluated_at)).limit(20)).all()
    evaluation_data = [{
        "model_name": e.model_name, "dataset_name": e.dataset_name,
        "metrics": e.metrics, "evaluated_at": e.evaluated_at.isoformat(),
    } for e in evaluations]
    if metrics is not None:
        evaluation_data.insert(0, {
            "model_name": "area-poisson",
            "dataset_name": "Configured local training input",
            "metrics": metrics,
            "evaluated_at": datetime.fromtimestamp(metrics_path.stat().st_mtime, timezone.utc).isoformat(),
        })
    return {"models": result, "evaluations": evaluation_data, "evaluation_error": evaluation_error}


@app.get("/api/audit")
def list_audit(limit: int = 200, db: Session = Depends(get_db), user: User = Depends(require_operator)):
    rows = db.scalars(select(AuditLog).order_by(desc(AuditLog.created_at)).limit(min(max(limit, 1), 500))).all()
    return [{"id": row.id, "user_id": row.user_id, "action": row.action, "resource_type": row.resource_type,
             "resource_id": row.resource_id, "details": row.details, "created_at": row.created_at.isoformat()}
            for row in rows]
