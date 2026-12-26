"""Opaque cursors for chat result pages.

A cursor names a search kept in the conversation (``search_id``) and how many
of its records were already delivered. It carries no query text and is only
usable inside its own conversation, whose ownership is checked separately.

Asking twice for the same cursor (a retry after a lost response) returns the
same records again instead of skipping a page.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from typing import Any

_SEARCH_ID_RE = re.compile(r"^[a-f0-9]{16}$")
MAX_OFFSET = 100_000


class InvalidCursor(ValueError):
    """The cursor is malformed or belongs to a search that no longer exists."""


def encode(search_id: str, offset: int) -> str:
    raw = json.dumps([search_id, int(offset)], separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(cursor: str) -> tuple[str, int]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        value = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except (ValueError, binascii.Error, UnicodeError) as exc:
        raise InvalidCursor("malformed cursor") from exc
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not isinstance(value[0], str)
        or not _SEARCH_ID_RE.match(value[0])
        or isinstance(value[1], bool)
        or not isinstance(value[1], int)
        or not 0 <= value[1] <= MAX_OFFSET
    ):
        raise InvalidCursor("malformed cursor")
    return value[0], value[1]


def search_id(state: dict[str, Any], near: dict[str, Any] | None) -> str:
    """Identity of a result list: everything that decides its contents."""
    payload = {
        key: state.get(key)
        for key in (
            "entity",
            "keywords",
            "location",
            "location_any",
            "filters",
            "strict_filters",
            "related",
            "related_role",
            "sort",
            "module",
            "exclude",
        )
    }
    payload["near"] = [near.get("city"), near.get("country")] if near else None
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:16]
