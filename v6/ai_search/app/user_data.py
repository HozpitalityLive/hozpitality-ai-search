"""Private search history and saved searches (MongoDB).

``ai_search_history``   recent text searches of one user or guest session
``ai_saved_searches``   searches a signed-in member chose to keep

Every document has an ``owner_key`` ("user:<id>" from a verified token, or
"guest:<random session id>") and every query filters on it, so one visitor can
never read, run or delete another visitor's entries. History expires on its
own (TTL index).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from pymongo import ASCENDING, DESCENDING
from pymongo.collection import Collection

from .alerts import EVERY, AlertEngine, CHANNELS, default_frequency, module_of
from .config import settings
from .observability import timed
from .presentation import applied_filters

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{20,64}$")


def owner_key(user_id: str | None, session_id: str | None) -> str | None:
    """Who a request's private data belongs to, or None when unknown."""
    if user_id:
        return f"user:{user_id}"
    if session_id and _SESSION_RE.match(session_id):
        return f"guest:{session_id}"
    return None


class UserDataRepository:
    def __init__(
        self, history: Collection, saved: Collection, preferences: Collection, alerts: AlertEngine
    ):
        self.history = history
        self.saved = saved
        self.preferences = preferences
        self.alerts = alerts

    def ensure_indexes(self) -> None:
        self.history.create_index(
            [("owner_key", ASCENDING), ("query_key", ASCENDING)],
            unique=True, name="idx_history_owner_query",
        )
        self.history.create_index(
            [("owner_key", ASCENDING), ("searched_at", DESCENDING)], name="idx_history_owner_recent"
        )
        self.history.create_index(
            [("expires_at", ASCENDING)], expireAfterSeconds=0, name="idx_history_expires"
        )
        self.saved.create_index(
            [("owner_key", ASCENDING), ("created_at", DESCENDING)], name="idx_saved_owner_created"
        )
        self.preferences.create_index([("owner_key", ASCENDING)], unique=True, name="idx_prefs_owner")
        self.preferences.create_index(
            [("expires_at", ASCENDING)], expireAfterSeconds=0, name="idx_prefs_expires"
        )
        self.alerts.ensure_indexes()

    # -- history ----------------------------------------------------------

    def record(self, owner: str | None, query: str, module: str | None) -> None:
        query = " ".join((query or "").split())[:200]
        if not owner or len(query) < 2:
            return
        now = datetime.now(timezone.utc)
        with timed("mongo_ms"):
            self.history.update_one(
                {"owner_key": owner, "query_key": query.casefold()},
                {
                    "$set": {
                        "query": query,
                        "module": module,
                        "searched_at": now,
                        "expires_at": now + timedelta(days=max(1, settings.history_ttl_days)),
                    },
                    "$setOnInsert": {"item_id": uuid4().hex},
                },
                upsert=True,
            )
            extra = [
                row["_id"]
                for row in self.history.find({"owner_key": owner}, {"_id": 1})
                .sort([("searched_at", DESCENDING)])
                .skip(settings.history_max_items)
                .limit(50)
            ]
            if extra:
                self.history.delete_many({"_id": {"$in": extra}, "owner_key": owner})

    def recent(self, owner: str | None, limit: int = 8) -> list[dict[str, Any]]:
        if not owner:
            return []
        with timed("mongo_ms"):
            rows = list(
                self.history.find({"owner_key": owner})
                .sort([("searched_at", DESCENDING)])
                .limit(min(max(limit, 1), settings.history_max_items))
            )
        return [
            {
                "id": row.get("item_id"),
                "query": row.get("query"),
                "module": row.get("module"),
                "searched_at": row.get("searched_at"),
            }
            for row in rows
        ]

    def forget(self, owner: str | None, item_id: str | None = None) -> int:
        """Delete one entry, or all of the owner's history."""
        if not owner:
            return 0
        query: dict[str, Any] = {"owner_key": owner}
        if item_id is not None:
            query["item_id"] = str(item_id)
        with timed("mongo_ms"):
            return int(self.history.delete_many(query).deleted_count)

    # -- saved searches ---------------------------------------------------

    def save(
        self, owner: str, *, title: str, query: str, search: dict[str, Any],
        frequency: str | None = None, channels: list[str] | None = None,
        replace_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Store a search, or change the one it replaces. None when the member
        already has the maximum. ``frequency`` "off" keeps it without alerts."""
        now = datetime.now(timezone.utc)
        key = search.get("search_id")
        with timed("mongo_ms"):
            existing = None
            if replace_id:
                existing = self.saved.find_one({"owner_key": owner, "item_id": str(replace_id)})
                if existing is None:
                    raise KeyError(replace_id)
            elif key:
                existing = self.saved.find_one({"owner_key": owner, "search.search_id": key})
            if existing is None and self.saved.count_documents({"owner_key": owner}) >= settings.saved_max_items:
                return None
            row = existing or {
                "item_id": uuid4().hex, "owner_key": owner, "created_at": now,
                "frequency": "off", "channels": list(CHANNELS[:2]), "active": True,
            }
            changed = existing is None or (existing.get("search") or {}).get("search_id") != key
            before = row.get("frequency") or "off"
            row = {
                **row, "title": title[:120], "query": query[:300], "search": search, "updated_at": now,
                "frequency": frequency or before,
                "channels": channels if channels is not None else row.get("channels") or list(CHANNELS[:2]),
            }
            if module_of(search) is None:
                row["frequency"] = "off"
            if row["frequency"] != "off" and (changed or before == "off"):
                row.update(self.alerts.start(row))
            self._store(owner, row)
        return self._saved_view(row)

    def _store(self, owner: str, row: dict[str, Any]) -> None:
        self.saved.update_one(
            {"owner_key": owner, "item_id": row["item_id"]},
            {"$set": {k: v for k, v in row.items() if k != "_id"}},
            upsert=True,
        )

    def update_saved(self, owner: str, item_id: str, changes: dict[str, Any]) -> dict[str, Any] | None:
        """Rename, pause, resume or change how often and where it notifies."""
        row = self.get_saved(owner, item_id)
        if row is None:
            return None
        before = (row.get("frequency") or "off", row.get("active", True))
        row.update({k: v for k, v in changes.items() if v is not None})
        if module_of(row.get("search") or {}) is None:
            row["frequency"] = "off"
        row["updated_at"] = datetime.now(timezone.utc)
        after = (row.get("frequency") or "off", row.get("active", True))
        if after != before and after[0] != "off" and after[1]:
            if before[0] == "off" or not before[1]:
                # Off or paused until now: what was added meanwhile is not news.
                row.update(self.alerts.start(row))
            else:
                row.update({"next_run": row["updated_at"] + EVERY[after[0]], "claimed_until": None})
        with timed("mongo_ms"):
            self._store(owner, row)
        return self._saved_view(row)

    def note_run(self, owner: str | None, item_id: str, count: int) -> None:
        if owner:
            self.saved.update_one(
                {"owner_key": owner, "item_id": item_id},
                {"$set": {"last_count": count, "last_run": datetime.now(timezone.utc)}},
            )

    def list_saved(self, owner: str) -> list[dict[str, Any]]:
        with timed("mongo_ms"):
            rows = list(
                self.saved.find({"owner_key": owner})
                .sort([("created_at", DESCENDING)])
                .limit(settings.saved_max_items)
            )
        return [self._saved_view(row) for row in rows]

    def get_saved(self, owner: str | None, item_id: str) -> dict[str, Any] | None:
        if not owner:
            return None
        with timed("mongo_ms"):
            return self.saved.find_one({"owner_key": owner, "item_id": str(item_id)})

    def delete_saved(self, owner: str, item_id: str) -> int:
        with timed("mongo_ms"):
            deleted = int(self.saved.delete_one({"owner_key": owner, "item_id": str(item_id)}).deleted_count)
            if deleted:
                self.alerts.forget(str(item_id))
        return deleted

    @staticmethod
    def _saved_view(row: dict[str, Any]) -> dict[str, Any]:
        search = row.get("search") or {}
        frequency = row.get("frequency") or "off"
        place = search.get("location") or {}
        return {
            "id": row.get("item_id"),
            "title": row.get("title"),
            "query": row.get("query"),
            "module": search.get("module") or search.get("entity"),
            "location": ", ".join(v for v in (place.get("city"), place.get("country")) if v) or None,
            "filters": applied_filters(search),
            "created_at": row.get("created_at"),
            "last_checked": row.get("last_checked"),
            "last_notified": row.get("last_notified"),
            "last_count": row.get("last_count"),
            "frequency": frequency,
            "channels": row.get("channels") or list(CHANNELS[:2]),
            "active": bool(row.get("active", True)),
            "status": "off" if frequency == "off" else "paused" if not row.get("active", True)
            else "retrying" if row.get("failures") else "active",
            "can_alert": module_of(search) is not None,
            "suggested_frequency": default_frequency(module_of(search)),
        }

    # -- personalisation ----------------------------------------------------

    def get_preferences(self, owner: str | None) -> dict[str, Any]:
        row = self.preferences.find_one({"owner_key": owner}) if owner else None
        row = row or {}
        return {
            "personalized": row.get("personalized", True),
            "dismissed": list(row.get("dismissed") or []),
            "removed_interests": list(row.get("removed_interests") or []),
            "ignore_before": row.get("ignore_before"),
        }

    def set_preferences(self, owner: str, action: str, value: str | None = None) -> dict[str, Any]:
        """dismiss | remove_interest | clear | reset | on | off"""
        now = datetime.now(timezone.utc)
        change: dict[str, Any] = {"$set": {"updated_at": now}}
        if owner.startswith("guest:"):
            change["$set"]["expires_at"] = now + timedelta(days=max(1, settings.history_ttl_days))
        if action in {"on", "off"}:
            change["$set"]["personalized"] = action == "on"
        elif action == "clear":
            # Earlier searches and clicks no longer shape suggestions.
            change["$set"]["ignore_before"] = now
        elif action == "reset":
            change["$set"].update({"dismissed": [], "removed_interests": []})
        elif value:
            field = "dismissed" if action == "dismiss" else "removed_interests"
            # The newest 100 are kept.
            change["$push"] = {field: {"$each": [value.casefold()[:160]], "$slice": -100}}
        with timed("mongo_ms"):
            self.preferences.update_one({"owner_key": owner}, change, upsert=True)
        return self.get_preferences(owner)
