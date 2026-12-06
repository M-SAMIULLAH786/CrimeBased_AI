# Architecture

The prototype has three main surfaces: a Streamlit dashboard, a FastAPI service, and a SQLAlchemy persistence layer. Engine code under `src/` is deliberately independent of web concerns.

- `src/historical.py`: validates incident CSVs, aggregates to a complete area-day panel, and compares Poisson, Random Forest, CPU XGBoost, seasonal-naive, and occurrence-classification baselines using a shared chronological holdout.
- `src/anomaly.py`: explicit threshold checks for known sensor metrics; unknown metrics are not silently classified as safe.
- `src/fusion.py`: transparent rule decisions; repeated open alerts for the same area/category are deduplicated over five minutes.
- `src/vision.py`: bounded OpenCV frame sampling and normalized inter-frame pixel-difference summaries; no safety event labels or alerts.
- `backend/`: API schemas, HMAC-signed bearer authentication, role checks, SQLAlchemy entities, and API routes.
- `dashboard/`: API-backed Streamlit client; operator actions call backend endpoints.

PostgreSQL is the Docker deployment database; local development defaults to SQLite. SQLAlchemy creates the schema on application startup. Alembic migration history and automated schema upgrades remain future work.

The vision routes process uploaded clips offline, sample a bounded number of frames, record only a small motion summary for camera-associated clips, and discard the temporary upload. No event weights or camera stream worker are included. Camera entries only record operator-supplied authorized configuration; their stream URLs are never opened.

## Trust boundaries

The server validates request shapes and requires signed bearer tokens for all data routes. Operator/admin roles can submit or change operational records. Read-only roles can access data but cannot create or verify alerts. No endpoint contacts an external emergency service. All interventions remain human-controlled.

## Repository audit snapshot (2026-12-06)

1. `dashboard/app.py` is the authenticated Streamlit client and can route public users to the standalone synthetic demo.
2. `dashboard/demo.py` is a self-contained synthetic public demo with map, timeline, operations, scenario, and model pages.
3. `backend/main.py` exposes FastAPI routes for incidents, predictions, cameras, uploaded-video inspection, sensors, alerts, dashboard summaries, and model status.
4. `backend/models.py` persists users, roles, areas, incidents, predictions, cameras, camera events, sensors, alerts, response actions, model metadata, and audit logs.
5. `backend/security.py` implements salted scrypt password hashes, signed expiring bearer tokens, and operator/admin authorization.
6. `backend/database.py` configures SQLAlchemy with SQLite by default and PostgreSQL when configured.
7. `src/analytics.py` provides incident filtering and basic data-quality summaries.
8. `src/anomaly.py` applies explicit sensor thresholds; `src/fusion.py` combines signals into advisory, human-reviewed alert recommendations.
9. `src/historical.py` validates CSV incidents, creates a daily area panel, and compares Poisson, Random Forest, XGBoost, seasonal-naive, and logistic occurrence models.
10. Existing historical evaluation is a single chronological holdout, not expanding-window validation; seasonal-naive was best on the recorded synthetic holdout.
11. `src/vision.py` provides bounded OpenCV frame processing, HOG pedestrian-shape observations, optional Gemini/Hugging Face review, and an event-detector protocol.
12. No locally trained event-specific vision weights or independently labeled clip benchmark are present; frame-difference observations are not validated safety events.
13. Camera records are authorization metadata only; the current API does not contact configured RTSP/file streams and has no continuous worker.
14. Alert lifecycle and audit records exist, but external notifications, false-alert dismissal metrics, and retention automation are absent.
15. CI currently runs Python 3.11 dependency installation and pytest; Alembic migrations, coverage, lint/type checks, and a Docker build job are not configured.
