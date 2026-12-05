import base64
import hashlib
import hmac
import os
import secrets
import time

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Role, User

bearer = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{base64.urlsafe_b64encode(salt).decode()}:{base64.urlsafe_b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_text, digest_text = stored.split(":", 1)
        salt = base64.urlsafe_b64decode(salt_text)
        expected = base64.urlsafe_b64decode(digest_text)
        actual = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
        return hmac.compare_digest(expected, actual)
    except (ValueError, TypeError):
        return False


def _secret() -> bytes:
    secret = os.getenv("SAFEGUARD_SECRET_KEY", "")
    if len(secret) < 32:
        raise RuntimeError("SAFEGUARD_SECRET_KEY must be configured with at least 32 characters.")
    return secret.encode()


def issue_token(user_id: int) -> str:
    expires = int(time.time()) + int(os.getenv("SAFEGUARD_TOKEN_TTL_MINUTES", "60")) * 60
    body = f"{user_id}.{expires}".encode()
    signature = hmac.new(_secret(), body, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(body + b"." + signature).decode().rstrip("=")


def _decode_token(token: str) -> int:
    try:
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        user_text, expiry_text, signature = raw.split(b".", 2)
        body = user_text + b"." + expiry_text
        expected = hmac.new(_secret(), body, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected) or int(expiry_text) < int(time.time()):
            raise ValueError
        return int(user_text)
    except (ValueError, TypeError):
        raise HTTPException(status_code=401, detail="Invalid or expired access token.") from None


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bearer token required.")
    user = db.get(User, _decode_token(credentials.credentials))
    if user is None or not user.active:
        raise HTTPException(status_code=401, detail="User is inactive or unavailable.")
    return user


def require_operator(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> User:
    role = db.get(Role, user.role_id)
    if role is None or role.name not in {"operator", "admin"}:
        raise HTTPException(status_code=403, detail="Operator role required.")
    return user


def create_user(db: Session, username: str, password: str, role_name: str = "admin") -> User:
    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")
    role = db.scalar(select(Role).where(Role.name == role_name))
    if role is None:
        role = Role(name=role_name)
        db.add(role)
        db.flush()
    user = User(username=username, password_hash=hash_password(password), role_id=role.id)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user
