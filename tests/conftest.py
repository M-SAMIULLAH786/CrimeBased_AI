import os
import sys
from pathlib import Path

os.environ["SAFEGUARD_DATABASE_URL"] = "sqlite:///./test_safeguard.db"
os.environ["SAFEGUARD_SECRET_KEY"] = "test-key-not-for-production-0123456789"
os.environ["ADMIN_USERNAME"] = "test-admin"
os.environ["ADMIN_PASSWORD"] = "a-very-long-test-admin-password"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from backend.database import Base, engine, SessionLocal
from backend.main import app
from backend.models import Role
from backend.security import create_user


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        for role in ("admin", "operator", "analyst", "viewer"):
            db.add(Role(name=role))
        db.commit()
        create_user(db, "test-operator", "a-very-long-test-password", "operator")
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(engine)


@pytest.fixture()
def auth_headers(client):
    response = client.post("/api/auth/token", json={
        "username": "test-operator", "password": "a-very-long-test-password",
    })
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
