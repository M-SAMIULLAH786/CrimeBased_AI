# SafeGuard AI

SafeGuard AI is a local-first public-safety prototype for **area-level incident analytics**, environmental sensor monitoring, and human-reviewed alerts. It does not score people, identify faces, make enforcement decisions, or connect to cameras without an operator-provided authorized stream.

> **Prototype status:** the repository contains no real incident/video datasets or trained computer-vision weights. The included sample records are explicitly synthetic. Historical estimates are only available after training on a supplied CSV; the video endpoint inspects a video file but does not claim to detect events. Do not use this prototype for emergency dispatch or operational decisions.

## What works

- FastAPI backend with authentication, role checks, input validation, and audit records.
- SQLite by default, with PostgreSQL configuration for Docker/local deployments.
- Incident and area-level prediction APIs, sensor threshold/anomaly processing, camera configuration records, alerts, verification, resolution, and dashboard summaries.
- A transparent rule-based signal fusion and response recommendation engine. Verified emergency alerts bypass historical risk scoring.
- CSV preprocessing and chronological comparisons of Poisson, Random Forest, CPU XGBoost, seasonal-naive count baselines, plus Logistic Regression for the separate incident-occurrence task.
- Live Camera uses browser-authorized WebRTC video and CPU OpenCV HOG to draw boxes around pedestrian-like shapes in real time; it does not record frames or identify people. WebRTC may require a TURN server on restrictive networks, and browser camera permission plus HTTPS are required. This is a basic shape detector, not a validated safety or person-tracking system.\n- Offline OpenCV video processing measures sampled-frame visual change and pedestrian-like shapes. The demo displays extracted evidence frames and can optionally upload the full explicitly selected clip to Gemini for temporal descriptions of visible safety-related events. This is not a trained crime detector, does not identify people, and does not generate verified incidents or alerts; camera-associated processing only accepts uploaded clips and never contacts a configured stream URL.
- Streamlit dashboard with login and incident, sensor, map-summary, alert, model, and camera views.
- Deterministic synthetic data generation for local testing, clearly labeled as synthetic.

## Quick start (Python 3.11)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
# Windows PowerShell: Copy-Item .env.example .env
# macOS/Linux: cp .env.example .env
python -c "from pathlib import Path; import secrets; p=Path('.env'); p.write_text(p.read_text().replace('replace-with-a-random-secret-at-least-32-characters', secrets.token_urlsafe(32)))"
uvicorn backend.main:app --reload
```

In another terminal, activate the same environment and run:

```bash
streamlit run dashboard/app.py
```

The API is at `http://127.0.0.1:8000`; interactive API documentation is at `/docs`. Set `SAFEGUARD_DATABASE_URL` in `.env` to a PostgreSQL URL to use PostgreSQL. SQLite is the local default. On first startup, tables and the initial `ADMIN_USERNAME` account are created automatically. If `ADMIN_PASSWORD` is unset, a cryptographically random password is generated once and printed to the API startup log; save it and configure it in the environment before restarting. The application creates tables on startup; formal Alembic migrations are not yet included.

For a reproducible synthetic walkthrough:

```bash
python scripts/generate_synthetic_data.py --output data/synthetic/incidents.csv
python scripts/train_historical.py --input data/synthetic/incidents.csv --output models/historical
python scripts/import_incidents.py --input data/synthetic/incidents.csv --synthetic
pytest
```

Synthetic data is not evidence about real crime patterns. The model command prints and saves metrics for its chronological holdout; it does not claim that those metrics generalize to a real population. Public data acquisition is intentionally not automated: choose a lawful, documented local dataset and review its license, coverage, and bias before use.

## Docker

`docker compose up --build` starts PostgreSQL, the API, and the dashboard. Configure `SAFEGUARD_SECRET_KEY`, `SAFEGUARD_DB_PASSWORD`, and `ADMIN_USERNAME` in the shell or an ignored `.env` file before startup. If `ADMIN_PASSWORD` is omitted, the API generates one and prints it once at startup. The database is persisted in a named volume; a locally trained model can be mounted read-only from `models/historical/`.

## Free public demo on Streamlit Community Cloud

The public demo runs entirely in Streamlit and uses deterministic synthetic records; it does not connect to the authenticated API, a database, or any paid service. The existing authenticated API-backed dashboard remains available when demo mode is disabled.

1. In Streamlit Community Cloud, create an app from this repository's `main` branch and set the entry point to `dashboard/app.py`. Select **Python 3.11** in Advanced settings.
2. In **Settings → Secrets**, add `SAFEGUARD_DEMO_MODE = "true"`. The same setting can be provided as an environment variable when running outside Community Cloud.
3. Deploy. The app opens directly in demo mode with no username or password. Alternatively, use `dashboard/demo.py` as the entry point for the standalone demo.

For local use, set `SAFEGUARD_DEMO_MODE=true` before running `streamlit run dashboard/app.py`. To launch the standalone demo, run `streamlit run dashboard/demo.py`. Demo incidents, sensors, alerts, map summaries, and forecasts are synthetic and labeled as such. Video inspection accepts only files uploaded by the viewer. Optional Gemini review uses `gemini-2.5-flash` by default and sends up to 8 still frames sampled at approximately one frame per second (bounded to 8 frames), rather than uploading the full clip. Transient Gemini errors (429/5xx/network) use exponential backoff (2, 4, 8, and 16 seconds); this cannot override exhausted daily quotas. Configure `GEMINI_API_KEY` in Streamlit Cloud → App settings → Secrets. Optionally set `SAFEGUARD_GEMINI_FRAME_MODEL` to another supported Gemini model. Hugging Face is an optional frame-based fallback: configure both `HF_TOKEN` and `HF_MODEL`; the model must currently list an enabled Inference Provider for your account. There is intentionally no hardcoded Hugging Face model because provider availability changes and an unsupported default would recreate HTTP 400 errors. The app never scores a person's dangerousness, identity, intent, or guilt. API availability and free-tier quotas are limited and can change; Google free-tier data-use terms also apply. If providers are unavailable or unconfigured, offline OpenCV observations and evidence pictures still work.

## Authenticated backend deployment

The following optional deployment runs the API-backed mode. It is not needed for the free Community Cloud demo.

The repository includes `render.yaml` for the FastAPI service and a persistent Render PostgreSQL database. The Blueprint generates `SAFEGUARD_SECRET_KEY` and `ADMIN_PASSWORD`; set `ADMIN_USERNAME` when prompted. Render connects the database as `SAFEGUARD_DATABASE_URL`, and the backend normalizes Render's PostgreSQL URL to the installed psycopg v3 driver. Render's database plan is paid; review the plan and pricing before creating resources.

1. In Render, choose **New + → Blueprint**, connect this repository, and select `feat/safeguard-ai-prototype` (or the branch you intend to deploy). Review the generated web service and PostgreSQL resource, enter `ADMIN_USERNAME`, and apply the Blueprint.
2. Wait for the API health check to pass. Copy the actual service URL from Render; its health endpoint is `<Render service URL>/api/health`.
3. In Streamlit Community Cloud, create an app from this repository and branch, with `dashboard/app.py` as the entry point. Choose **Python 3.11** in Advanced settings. In the app's **Settings → Secrets**, add the root-level key `SAFEGUARD_API_URL = "<actual Render service URL>"` (no trailing slash).
4. Copy the actual `https://<your-app>.streamlit.app` origin. In Render's API service **Environment**, set `SAFEGUARD_CORS_ORIGINS` to that exact origin (scheme and host only), save, and redeploy.
5. Read the generated `ADMIN_PASSWORD` from the Render service environment, then sign in to the Streamlit app using it and the configured `ADMIN_USERNAME`. Change/store these values securely; do not commit them.

Required deployment environment variables: `SAFEGUARD_DATABASE_URL` (from the Render database), `SAFEGUARD_SECRET_KEY` (generated), `ADMIN_USERNAME` (chosen by you), `ADMIN_PASSWORD` (generated or chosen securely), and `SAFEGUARD_CORS_ORIGINS` (the exact Streamlit origin). `SAFEGUARD_TOKEN_TTL_MINUTES` is optional and defaults to 60. Do not use a guessed service URL; use the URL assigned by Render.

## Windows scripts

`setup_windows.ps1` creates a virtual environment and installs dependencies. `run_windows.ps1` starts the API and dashboard in separate PowerShell windows after setup and admin configuration.

## API outline

All `/api/*` endpoints except `/api/health` and `/api/auth/token` require a bearer token. Create an administrator with `python scripts/create_admin.py` or set `ADMIN_USERNAME` and `ADMIN_PASSWORD` before starting the API.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness and configured database backend |
| POST | `/api/auth/token` | Exchange username/password for an access token |
| GET/POST | `/api/incidents` | Read or submit incident reports |
| GET | `/api/predictions` | Read stored area-level prediction records |
| POST | `/api/predict` | Request an advisory from a trained local model |
| POST | `/api/video/analyze` | Sample uploaded video frames for visual-change summaries; no event detector |
| GET/POST | `/api/cameras` | List/add explicitly authorized camera configurations |
| POST | `/api/cameras/{id}/analyze` | Process an uploaded clip offline for an authorized camera record |
| GET | `/api/cameras/{id}/events` | Read stored offline clip summaries |
| POST | `/api/sensors` | Store readings and evaluate safety thresholds |
| GET/POST | `/api/alerts` | Read alerts or submit a structured signal for fusion |
| POST | `/api/alerts/{id}/verify` | Verify or dismiss an alert (operator role required) |
| POST | `/api/alerts/{id}/assign` | Assign a response action after verification |
| POST | `/api/alerts/{id}/resolve` | Resolve an alert (operator role required) |
| GET | `/api/dashboard` | Aggregated operational summary |
| GET | `/api/models/status` | Model and detector availability/limitations |

## Data format and model

Incident CSV training expects `timestamp`, `area_id`, `latitude`, and `longitude`. It compares Poisson, Random Forest, CPU XGBoost, and area/weekday seasonal-naive count baselines on an 80/20 split by distinct chronological dates. Logistic Regression is evaluated separately for binary incident occurrence (`count > 0`), with precision/recall/F1/false-positive rate and a confusion matrix; it is not presented as a count model. Zero-count area-days assume complete reporting coverage throughout the input date range. If the CSV marks records as synthetic, the trained model's evaluation metadata and predictions retain that synthetic flag. `scripts/import_incidents.py` loads validated rows into the configured database. A PoissonRegressor predicts **daily area incident counts**, not people or individual behavior. A dataset with insufficient history or area coverage will fail validation instead of producing misleading metrics.

No public dataset is bundled or downloaded. See [Dataset notes](docs/DATASETS.md), [model limitations](docs/MODELS.md), [privacy and security](docs/PRIVACY.md), and [development log](DEVELOPMENT_LOG.md).

## Known limitations

- No locally trained CV event detectors, live camera-stream worker, notification integration, or external emergency dispatch. Optional Gemini frame descriptions are fallible and do not replace a validated event detector.
- Camera configuration is metadata-only; no stream is contacted by this prototype.
- Sensor anomaly detection uses explicit configurable safety thresholds and a robust statistical baseline; it is not a validated emergency detector.
- Authentication is password-hash plus signed bearer token and has no refresh flow, MFA, or production secret-management integration.
- No formal database migrations, fine-grained retention job, demographic fairness evaluation, or production deployment hardening.
- Geographic outputs are area IDs/coordinates supplied by the operator. They are not validated across jurisdictions.

Contributions should preserve the explicit separation of synthetic and operational data and the human-verification requirement.

### Scenario Lab

The demo includes an interactive what-if scenario calculator. Select a synthetic area, choose a historical baseline window, and apply a hypothetical percentage change to the historical daily average. It visualizes the resulting arithmetic scenario and exports the assumptions as JSON. This is not a predictive model or operational recommendation; outputs are explicitly synthetic and depend only on the user's selected assumptions.
