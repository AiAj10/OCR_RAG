"""User authentication and category-level access control."""
import json
import hashlib
from pathlib import Path
from typing import Optional

from src.config import USERS_FILE, ACTIVE_CATEGORIES


class AccessControl:
    def __init__(self, users_file: Path = USERS_FILE):
        self._file = users_file
        self._data = self._load()

    def _load(self) -> dict:
        if not self._file.exists():
            return {"users": {}}
        with open(self._file) as f:
            return json.load(f)

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        """Return user record on success, None on failure."""
        user = self._data["users"].get(username)
        if not user:
            return None
        # Plain-text comparison for demo; swap for bcrypt in production
        if user["password"] != password:
            return None
        return {"username": username, **user}

    def get_allowed_categories(self, user: dict) -> list[str]:
        """Return categories the user may access (intersected with active ones)."""
        allowed = user.get("allowed_categories", [])
        if allowed == "__all__":
            return sorted(ACTIVE_CATEGORIES)
        # Intersect with what actually exists in data/
        return sorted(set(allowed) & set(ACTIVE_CATEGORIES))

    def can_access_category(self, user: dict, category: str) -> bool:
        allowed = user.get("allowed_categories", [])
        if allowed == "__all__":
            return True
        return category in allowed

    def is_admin(self, user: dict) -> bool:
        return user.get("role") == "admin"
