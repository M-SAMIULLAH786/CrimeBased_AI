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
