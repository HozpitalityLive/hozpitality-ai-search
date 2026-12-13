"""Who is chatting: Hozpitality member identity from the site's JWT.

The browser holds the SimpleJWT access token issued by the Django backend.
Instead of sharing Django's signing secret with this service, the token is
checked by Django itself (SimpleJWT ``TokenVerifyView``); the user id is then
read from the verified token's payload. Results are cached until the token
expires so a conversation costs one verification, not one per turn.

When ``HOZ_TOKEN_VERIFY_URL`` is not configured every caller is a guest.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Any

import httpx

from .config import settings
from .observability import log_event, metrics

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$")
_USER_ID_RE = re.compile(r"^[0-9]{1,20}$")
_MAX_CACHE_SECONDS = 600
_NEGATIVE_CACHE_SECONDS = 60


def bearer_token(header_value: str | None) -> str | None:
    """The token from an ``Authorization: Bearer <token>`` header."""
    if not header_value:
        return None
    scheme, _, token = header_value.strip().partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None


def _payload(token: str) -> dict[str, Any] | None:
    try:
        part = token.split(".")[1]
        part += "=" * (-len(part) % 4)
        data = json.loads(base64.urlsafe_b64decode(part.encode()))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


class TokenVerifier:
    def __init__(
        self,
        verify_url: str | None = None,
        *,
        timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
        max_entries: int = 10_000,
    ) -> None:
        self.verify_url = (
            settings.token_verify_url if verify_url is None else verify_url
        ).strip()
        self.timeout = (
            settings.token_verify_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self._transport = transport
        self._cache: OrderedDict[str, tuple[str | None, float]] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_entries

    @property
    def enabled(self) -> bool:
        return bool(self.verify_url)

    def _cached(self, key: str) -> tuple[bool, str | None]:
        now = time.time()
        with self._lock:
            hit = self._cache.get(key)
            if hit is None:
                return False, None
            if hit[1] <= now:
                self._cache.pop(key, None)
                return False, None
            self._cache.move_to_end(key)
            return True, hit[0]

    def _store(self, key: str, user_id: str | None, until: float) -> None:
        with self._lock:
            self._cache[key] = (user_id, until)
            self._cache.move_to_end(key)
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)

    def user_id(self, token: str | None) -> str | None:
        """Verified member id for ``token``, or None (guest / invalid / disabled)."""
        if not self.enabled or not token or len(token) > 4096:
            return None
        if not _TOKEN_RE.match(token):
            return None
        payload = _payload(token)
        if not payload:
            return None
        now = time.time()
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or exp <= now:
            return None
        user_id = str(payload.get("user_id") or "")
        if not _USER_ID_RE.match(user_id):
            return None

        key = hashlib.sha256(token.encode()).hexdigest()
        found, cached = self._cached(key)
        if found:
            return cached

        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.post(self.verify_url, json={"token": token})
        except Exception as exc:
            # Backend unreachable: treat as guest for now, do not cache.
            metrics.incr("auth_verify_errors")
            log_event(
                "auth_verify_error", level=logging.WARNING, error=type(exc).__name__
            )
            return None
        if response.status_code == 200:
            metrics.incr("auth_verified")
            self._store(key, user_id, min(float(exp), now + _MAX_CACHE_SECONDS))
            return user_id
        if response.status_code in (400, 401):
            metrics.incr("auth_rejected_token")
            self._store(key, None, now + _NEGATIVE_CACHE_SECONDS)
            return None
        metrics.incr("auth_verify_errors")
        log_event(
            "auth_verify_error", level=logging.WARNING, status=response.status_code
        )
        return None


_verifier: TokenVerifier | None = None
_verifier_lock = threading.Lock()


def get_verifier() -> TokenVerifier:
    global _verifier
    if _verifier is None:
        with _verifier_lock:
            if _verifier is None:
                _verifier = TokenVerifier()
    return _verifier


def set_verifier(verifier: TokenVerifier | None) -> None:
    global _verifier
    with _verifier_lock:
        _verifier = verifier
