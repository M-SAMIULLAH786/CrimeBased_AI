# Development log

## 2026-12-05 — Initial implementation

- Inspected repository: one-line README, no application code, dependencies, tests, or migrations; initial branch was `main` and clean.
- Added FastAPI/SQLAlchemy service, SQLite default and PostgreSQL Compose service, password hashing, signed expiring tokens, roles, data entities, input validation, audit records, and alert lifecycle.
- Added sensor threshold monitoring, transparent signal fusion, response recommendations, CSV preprocessing, chronological Poisson baseline training/evaluation, and synthetic-only data generator.
- Added video upload metadata inspection. No event detector or camera connection is claimed; temporary uploads are removed.
- Added Streamlit dashboard pages, Windows helpers, Docker Compose, docs, and CI tests.
- Trained and compared Poisson, Random Forest, CPU XGBoost, seasonal-naive area/weekday, and Logistic occurrence models on 776 generated synthetic points with a 540 area-day panel and a chronological 432/108 area-day split. Holdout regression MAE/RMSE: Poisson 1.08729/1.32053; Random Forest 1.07221/1.33818; XGBoost 1.06362/1.31664; seasonal-naive 1.03616/1.30622. The simple baseline performed best on this synthetic holdout. Logistic occurrence FPR was 1.0, so it is clearly unsuitable as an operational detector.
- Added offline frame-difference processing and an authorized-camera clip workflow. It never opens camera URLs, performs safety classification, or creates alerts; uploaded clips are deleted while motion summaries are audited.
- Validation: final full suite passed (17 tests), including offline video processing and camera authorization guards. Python compilation passed; synthetic CSV import was repeat-safe and retained all 776 synthetic flags; trained-model inference returned a nonnegative estimate. Final Docker image built; Compose YAML parsed, but Docker Compose execution could not be run because the Compose CLI/plugin is absent. Earlier API health and dashboard login probes responded, but post-rebuild container smoke probes were blocked by tool authorization. Local branch/worktree status was verified; configured remote URL inspection was blocked because it could expose credentials, while the push itself succeeded.
- Training emitted a Scikit-learn/SciPy `OptimizeWarning` about an ignored `iprint` option; training completed and holdout metrics were produced. This does not constitute operational model validation.
- Remaining: no real/public dataset acquisition or trained vision weights, no validated CV event detector or live authorized camera worker, no formal migration system, retention scheduler, external alert integration, or production hardening.

## 2026-12-06 — Repository audit and baseline

- Audited the current README, development log, architecture/dataset/model/privacy/API documentation, backend modules, source engines, dashboard entry points, scripts, requirements, Docker/Compose/Render configuration, test inventory, and CI workflow.
- Added a 15-line architecture and gap snapshot to `docs/ARCHITECTURE.md`; existing architecture content was retained.
- Baseline repository commit: `d0ab62ceb2e0a5b0bca3092bafe13b7a96b72bf2`. GitHub Actions run [47671969046](https://github.com/M-SAMIULLAH786/CrimeBased_AI/actions/runs/47671969046) completed with conclusion `success` using Python 3.11 and the existing `pytest -q` workflow. This verifies the committed CI baseline; a fresh local pytest invocation was not available in this GitHub-connected environment.
- Baseline limitations confirmed: no lawful real dataset is supplied under `data/raw/`; no labeled held-out video clips or trained local vision weights are present; camera URLs are not contacted; no worker, notifier, Alembic migrations, or retention job exists.
- No application behavior or model logic was changed in this audit step. Subsequent phases must not fabricate data, labels, model weights, evaluation metrics, or operational claims.
