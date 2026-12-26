"""Accounts and sessions: scrypt password hashes, random session tokens stored hashed.

uv run python -m ai_interviewer.auth make-admin you@example.com
"""

import hashlib
import hmac
import secrets
import sys
import threading
import time
from datetime import UTC, datetime, timedelta

from ai_interviewer.config import settings

_PARAMS = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_PARAMS)
    return f"{salt.hex()}:{digest.hex()}"


_DUMMY = hash_password("no such user")  # so unknown emails take as long as wrong passwords


def verify_password(password: str, stored: str | None) -> bool:
    salt = bytes.fromhex((stored or _DUMMY).split(":")[0])
    return hmac.compare_digest(hash_password(password, salt), stored or _DUMMY) and bool(stored)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(store, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(UTC) + timedelta(days=settings.SESSION_TTL_DAYS)
    store.add_session(token_hash(token), user_id, expires)
    return token


class Throttle:
    """At most LIMIT failed sign-ins per key in WINDOW seconds. In memory: one server process."""

    LIMIT, WINDOW = 5, 15 * 60

    def __init__(self):
        self._failures: dict = {}
        self._lock = threading.Lock()

    def _recent(self, key) -> list[float]:
        cutoff = time.monotonic() - self.WINDOW
        return [t for t in self._failures.get(key, []) if t > cutoff]

    def blocked(self, key) -> bool:
        with self._lock:
            return len(self._recent(key)) >= self.LIMIT

    def failed(self, key) -> None:
        with self._lock:
            self._failures[key] = [*self._recent(key), time.monotonic()]

    def clear(self, key) -> None:
        with self._lock:
            self._failures.pop(key, None)


if __name__ == "__main__":
    from ai_interviewer.store import Store

    if len(sys.argv) != 3 or sys.argv[1] != "make-admin":
        raise SystemExit("usage: python -m ai_interviewer.auth make-admin EMAIL")
    ok = Store().make_admin(sys.argv[2].strip().lower())
    print("done" if ok else "no account with that email; sign up first")
    raise SystemExit(0 if ok else 1)
