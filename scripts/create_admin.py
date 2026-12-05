import os
import sys

from sqlalchemy import select

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from backend.database import Base, SessionLocal, engine
from backend.models import Role
from backend.security import create_user


def main():
    username = os.getenv("ADMIN_USERNAME")
    password = os.getenv("ADMIN_PASSWORD")
    if not username or not password:
        raise SystemExit("Set ADMIN_USERNAME and ADMIN_PASSWORD in the environment first.")
    Base.metadata.create_all(engine)
    db = SessionLocal()
    try:
        if db.scalar(select(Role).where(Role.name == "admin")) is None:
            db.add(Role(name="admin"))
            db.commit()
        from backend.models import User

        if db.scalar(select(User).where(User.username == username)):
            raise SystemExit(f"User {username!r} already exists.")
        create_user(db, username, password, "admin")
        print(f"Administrator {username!r} created.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
