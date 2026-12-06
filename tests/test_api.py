import os

from sqlalchemy import select


import os

from sqlalchemy import select


def test_health_and_authentication_required(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/dashboard").status_code == 401


def test_demo_setting_does_not_disable_api_authentication(client, monkeypatch):
    monkeypatch.setenv("SAFEGUARD_DEMO_MODE", "true")
    assert client.get("/api/dashboard").status_code == 401


def test_health_checks_database_connection(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["database"] == "sqlite"


def test_initial_admin_account_is_created_at_startup(client):
    from backend.database import SessionLocal
    from backend.models import Role, User

    username = os.getenv("ADMIN_USERNAME", "admin")
    with SessionLocal() as db:
        admin = db.scalar(select(User).where(User.username == username))
        assert admin is not None
        role = db.get(Role, admin.role_id)
        assert role is not None and role.name == "admin"


def test_initial_admin_can_authenticate(client):
    response = client.post("/api/auth/token", json={
        "username": os.environ["ADMIN_USERNAME"],
        "password": os.environ["ADMIN_PASSWORD"],
    })
    assert response.status_code == 200
    assert response.json()["access_token"]


def test_postgresql_urls_use_psycopg_v3():
    from backend.database import build_engine

    for url in (
        "postgres://user:password@localhost/safeguard",
        "postgresql://user:password@localhost/safeguard",
    ):
        test_engine = build_engine(url)
        try:
            assert test_engine.dialect.driver == "psycopg"
        finally:
            test_engine.dispose()


def test_sensor_alert_verification_lifecycle(client, auth_headers):
    sensor = client.post("/api/sensors", headers=auth_headers, json={
        "sensor_id": "sensor-1", "area_id": "area-a", "metric": "smoke", "value": 0.9,
    })
    assert sensor.status_code == 201
    assert sensor.json()["anomaly"] is True
    alerts = client.get("/api/alerts", headers=auth_headers).json()
    assert len(alerts) == 1
    alert_id = alerts[0]["id"]
    verified = client.post(
        f"/api/alerts/{alert_id}/verify",
        headers=auth_headers,
        json={"decision": "verified", "note": "Reviewed by operator."},
    )
    assert verified.status_code == 200
    assert verified.json()["status"] == "verified"
    assigned = client.post(
        f"/api/alerts/{alert_id}/assign",
        headers=auth_headers,
        json={"action": "Dispatch authorized safety staff for review."},
    )
    assert assigned.status_code == 200
    assert assigned.json()["status"] == "action_assigned"
    resolved = client.post(
        f"/api/alerts/{alert_id}/resolve",
        headers=auth_headers,
        json={"resolution_note": "Safety team completed the check."},
    )
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"


def test_video_upload_rejects_nonvideo(client, auth_headers):
    response = client.post(
        "/api/video/analyze",
        headers=auth_headers,
        files={"file": ("sample.txt", b"not a video", "text/plain")},
    )
    assert response.status_code == 415


def test_video_upload_measures_frame_change_without_event_detection(client, auth_headers, tmp_path):
    import cv2
    import numpy as np
    import pytest

    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        pytest.skip("MJPG video encoding is unavailable in this environment.")
    writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.write(np.full((32, 32, 3), 255, dtype=np.uint8))
    writer.release()
    response = client.post(
        "/api/video/analyze",
        headers=auth_headers,
        files={"file": ("sample.avi", video_path.read_bytes(), "video/x-msvideo")},
    )
    assert response.status_code == 200
    assert response.json()["declared_frame_count"] == 2
    assert response.json()["sampled_frames"] == 2
    assert response.json()["mean_normalized_frame_difference"] > 0
    assert [event["type"] for event in response.json()["events"]] == ["rapid_visual_change"]
    assert response.json()["detector_status"] == "unavailable"
    assert response.json()["safety_inference"] == "none"
    assert response.json()["retained"] is False


def test_authorized_camera_clip_is_offline_and_auditable(client, auth_headers, tmp_path):
    import cv2
    import numpy as np
    import pytest

    camera = client.post("/api/cameras", headers=auth_headers, json={
        "name": "authorized-camera", "area_id": "area-a",
        "stream_url": "rtsp://camera.example/stream",
        "authorized": True, "enabled_categories": ["smoke"],
    })
    assert camera.status_code == 201
    camera_id = camera.json()["id"]
    video_path = tmp_path / "camera-clip.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        pytest.skip("MJPG video encoding is unavailable in this environment.")
    writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.write(np.full((32, 32, 3), 255, dtype=np.uint8))
    writer.release()

    response = client.post(
        f"/api/cameras/{camera_id}/analyze",
        headers=auth_headers,
        files={"file": ("camera-clip.avi", video_path.read_bytes(), "video/x-msvideo")},
    )
    assert response.status_code == 200
    assert response.json()["camera_stream_accessed"] is False
    assert [event["type"] for event in response.json()["observations"]] == ["rapid_visual_change"]
    assert response.json()["safety_inference"] == "none"
    history = client.get(f"/api/cameras/{camera_id}/events", headers=auth_headers)
    assert history.status_code == 200
    assert history.json()[0]["event_type"] == "uploaded_clip_motion_summary"
    assert history.json()[0]["details"]["analysis_mode"] == "offline_uploaded_clip"


def test_unauthorized_camera_cannot_process_uploaded_clip(client, auth_headers):
    from backend.database import SessionLocal
    from backend.models import Camera

    with SessionLocal() as db:
        camera = Camera(
            name="not-authorized",
            stream_url="rtsp://camera.example/stream",
            area_id="area-a",
            authorized=False,
            status="disconnected",
        )
        db.add(camera)
        db.commit()
        camera_id = camera.id
    response = client.post(
        f"/api/cameras/{camera_id}/analyze",
        headers=auth_headers,
        files={"file": ("clip.avi", b"not inspected", "video/x-msvideo")},
    )
    assert response.status_code == 403
    assert "explicitly authorized" in response.json()["detail"]


def test_camera_url_does_not_accept_embedded_credentials(client, auth_headers):
    response = client.post("/api/cameras", headers=auth_headers, json={
        "name": "authorized-camera", "area_id": "area-a",
        "stream_url": "rtsp://operator:password@camera.example/stream",
        "authorized": True, "enabled_categories": [],
    })
    assert response.status_code == 422


def test_area_prediction_requires_trained_model(client, auth_headers, monkeypatch):
    monkeypatch.setenv("SAFEGUARD_HISTORICAL_MODEL", "missing-model.joblib")
    response = client.post("/api/predict", headers=auth_headers, json={"area_id": "area-a"})
    assert response.status_code == 503
    assert "No trained historical model" in response.json()["detail"]
