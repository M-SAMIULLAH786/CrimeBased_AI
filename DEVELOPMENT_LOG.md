# Development log

## 2026-12-05 — Initial implementation

- Inspected repository: one-line README, no application code, dependencies, tests, or migrations; initial branch was `main` and clean.
- Added FastAPI/SQLAlchemy service, SQLite default and PostgreSQL Compose service, password hashing, signed expiring tokens, roles, data entities, input validation, audit records, and alert lifecycle.
- Added sensor threshold monitoring, transparent signal fusion, response recommendations, CSV preprocessing, chronological Poisson baseline training/evaluation, and synthetic-only data generator.
- Added video upload metadata inspection. No event detector or camera connection is claimed; temporary uploads are removed.
- Added Streamlit dashboard pages, Windows helpers, Docker Compose, docs, and CI tests.
- Trained the Poisson area-count baseline on 776 generated synthetic incident points and a complete daily area panel (540 area-days). Chronological date holdout: MAE 1.08729, RMSE 1.32053, 432 training area-days, 108 test area-days (May 25–June 29, 2025). These are synthetic-only pipeline checks, not real-world performance estimates.
- Validation: 11 pytest tests passed before final hardening; the final focused engine/data suite passed (6 tests). Python compilation passed; synthetic CSV import was repeat-safe and retained all 776 synthetic flags; trained-model inference returned a nonnegative estimate. Docker image built; an earlier API health check and the final Streamlit login page responded. Compose YAML parsed, but Docker Compose execution could not be run because the Compose CLI/plugin is absent. A post-rebuild API smoke test was blocked by tool authorization.
- Training emitted a Scikit-learn/SciPy `OptimizeWarning` about an ignored `iprint` option; training completed and the holdout metrics were produced. This does not constitute operational model validation.
- Remaining: no real/public dataset acquisition or trained vision weights, no validated CV event detector or live authorized camera worker, no formal migration system, retention scheduler, external alert integration, or production hardening.
