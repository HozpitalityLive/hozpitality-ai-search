"""Search alerts: a saved search that is run again and reports new records.

The alert is the saved search itself (``ai_saved_searches``), so there is one
definition of what was saved. This module only decides *what is new*; Django
owns notifications and delivers them (it knows the member's preferences,
devices and e-mail). The two sides talk over two server-to-server calls:

  run   claims the alerts that are due and returns the new records of each
  ack   says what happened: sent | skipped | gone | failed

Nothing is lost or repeated between them: new records stay in ``pending``
until they are acknowledged and are offered again (with the same delivery id)
when Django did not answer, and every acknowledged record is remembered in
``ai_alert_seen`` under a unique key.
"""

from __future__ import annotations

import copy
import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from pymongo import ASCENDING, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import BulkWriteError

from .config import settings
from .dialogue import entity_label
from .observability import log_event, metrics, timed
from .state import SEARCH_FIELDS, empty_state, to_plan

MODULES = ("job", "professional", "company", "product", "event", "article")
CHANNELS = ("in_app", "email", "push")
EVERY = {
    "instant": timedelta(minutes=15),
    "daily": timedelta(days=1),
    "weekly": timedelta(days=7),
}
# What a new alert uses when the member does not choose.
DEFAULT_FREQUENCY = {"job": "daily", "professional": "daily"}
LEASE = timedelta(minutes=10)
# Records can reach the search index a while after they were created.
INDEX_DELAY = timedelta(days=2)
LOOK_BACK = timedelta(days=7)
MAX_NEW = 100
SHOWN = 10
SEEN_DAYS = 400


def now() -> datetime:
    return datetime.now(timezone.utc)


def aware(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def module_of(search: dict[str, Any]) -> str | None:
    """The module an alert would watch, or None when it cannot be one."""
    if search.get("module") == "all":
        return None
    entity = search.get("entity") or search.get("module")
    return entity if entity in MODULES else None


def default_frequency(module: str | None) -> str:
    return DEFAULT_FREQUENCY.get(module or "", "weekly")


class AlertEngine:
    def __init__(self, saved: Collection, seen: Collection, search_service: Any):
        self.saved, self.seen, self.search = saved, seen, search_service

    def ensure_indexes(self) -> None:
        self.saved.create_index(
            [("active", ASCENDING), ("next_run", ASCENDING)], name="idx_saved_due"
        )
        self.seen.create_index([("item_id", ASCENDING)], name="idx_alert_seen_item")
        self.seen.create_index(
            [("expires_at", ASCENDING)], expireAfterSeconds=0, name="idx_alert_seen_expires"
        )

    # -- searching ----------------------------------------------------------

    def _state(self, row: dict[str, Any]) -> dict[str, Any]:
        stored, state = row.get("search") or {}, empty_state()
        for key in SEARCH_FIELDS:
            if stored.get(key) is not None:
                state[key] = copy.deepcopy(stored[key])
        return state

    def count(self, row: dict[str, Any]) -> int:
        """How many current records match."""
        plan = to_plan(self._state(row))
        result = self.search.execute_plan(
            plan, original=plan.original_query, limit=1, clarify=False, fallback=False
        )
        return 0 if result.get("partial_only") else int(result.get("total") or 0)

    def recent(self, row: dict[str, Any], since: datetime) -> list[dict[str, Any]]:
        """Current matches added since then, newest first. A record without a
        date is never called new."""
        state = self._state(row)
        state["filters"] = {**(state.get("filters") or {}), "added_since": since.isoformat()}
        plan = to_plan(state)
        result = self.search.execute_plan(
            plan, original=plan.original_query, limit=MAX_NEW, max_limit=MAX_NEW,
            clarify=False, sort="newest", window=300, counts=False, fallback=False,
        )
        if result.get("partial_only"):
            return []
        return [r for r in result.get("results") or [] if r.get("relevance") != "related"]

    # -- seen records ---------------------------------------------------------

    def _mark(self, item_id: str, ids: list[str]) -> None:
        if not ids:
            return
        expires = now() + timedelta(days=SEEN_DAYS)
        rows = [
            {"_id": f"{item_id}:{doc}", "item_id": item_id, "doc_id": doc, "expires_at": expires}
            for doc in dict.fromkeys(ids)
        ]
        try:
            self.seen.insert_many(rows, ordered=False)
        except BulkWriteError:
            pass  # already known: that is the point of the unique key

    def _unseen(self, item_id: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        keys = [f"{item_id}:{r['doc_id']}" for r in records]
        known = {row["_id"] for row in self.seen.find({"_id": {"$in": keys}}, {"_id": 1})}
        return [r for r in records if f"{item_id}:{r['doc_id']}" not in known]

    def start(self, row: dict[str, Any]) -> dict[str, Any]:
        """Everything that matches now is known, so only later records alert."""
        started = now()
        self.forget(row["item_id"])
        self._mark(row["item_id"], [r["doc_id"] for r in self.recent(row, started - INDEX_DELAY)])
        return {
            "watch_from": started, "last_checked": started, "last_count": self.count(row),
            "next_run": started + EVERY[row["frequency"]], "pending": None,
            "failures": 0, "last_error": None, "claimed_until": None,
        }

    def forget(self, item_id: str) -> None:
        self.seen.delete_many({"item_id": item_id})

    # -- scheduled run --------------------------------------------------------

    def _claim(self) -> dict[str, Any] | None:
        moment = now()
        return self.saved.find_one_and_update(
            {
                "active": True,
                "frequency": {"$in": list(EVERY)},
                "next_run": {"$lte": moment},
                "$or": [{"claimed_until": None}, {"claimed_until": {"$lte": moment}}],
            },
            {"$set": {"claimed_until": moment + LEASE}},
            sort=[("next_run", ASCENDING)],
            return_document=ReturnDocument.AFTER,
        )

    def run_due(self, limit: int = 50) -> dict[str, Any]:
        """New records of the alerts that are due. Alerts without any are
        finished here; the others wait for ``acknowledge``."""
        deliveries: list[dict[str, Any]] = []
        checked = failed = 0
        with timed("alerts_ms"):
            while checked < limit:
                row = self._claim()
                if row is None:
                    break
                checked += 1
                try:
                    delivery = self._check(row)
                except Exception as exc:
                    failed += 1
                    self._failed(row, type(exc).__name__)
                    continue
                if delivery:
                    deliveries.append(delivery)
        metrics.incr("alerts_checked", checked)
        metrics.incr("alerts_failed", failed)
        if checked:
            log_event("alerts_run", checked=checked, failed=failed, deliveries=len(deliveries))
        return {
            "deliveries": deliveries, "checked": checked, "failed": failed,
            "more": checked >= limit,
        }

    def _check(self, row: dict[str, Any]) -> dict[str, Any] | None:
        item_id = row["item_id"]
        pending = row.get("pending")
        if pending:
            # Not acknowledged last time. Only what is still public is offered.
            live = {
                str(d.get("_id"))
                for d in self.search.repository.fetch_by_ids([r["doc_id"] for r in pending["records"]])
                if d.get("is_live") is not False
            }
            records = [r for r in pending["records"] if r["doc_id"] in live]
            if not records:
                self._finish(row, [r["doc_id"] for r in pending["records"]])
                return None
            return self._delivery(row, {**pending, "records": records})
        checked = aware(row.get("last_checked")) or now()
        started = aware(row.get("watch_from")) or checked
        since = max(started - INDEX_DELAY, checked - LOOK_BACK)
        fresh = self._unseen(item_id, self.recent(row, since))
        update: dict[str, Any] = {"last_count": self.count(row), "last_checked": now()}
        if not fresh:
            self._finish(row, [], **update)
            return None
        pending = {
            "delivery_id": uuid4().hex,
            "total": len(fresh),
            "ids": [r["doc_id"] for r in fresh],
            "records": [self._record(r) for r in fresh[:SHOWN]],
        }
        self.saved.update_one({"_id": row["_id"]}, {"$set": {**update, "pending": pending}})
        return self._delivery({**row, **update}, pending)

    @staticmethod
    def _record(result: dict[str, Any]) -> dict[str, Any]:
        place = result.get("location") or {}
        return {
            "doc_id": result["doc_id"], "entity_id": result["entity_id"],
            "title": result["title"], "url": result.get("url"), "slug": result.get("slug"),
            "company": result.get("company"),
            "location": ", ".join(v for v in (place.get("city"), place.get("country")) if v) or None,
        }

    @staticmethod
    def _delivery(row: dict[str, Any], pending: dict[str, Any]) -> dict[str, Any]:
        module = module_of(row.get("search") or {})
        return {
            "alert_id": row["item_id"],
            "delivery_id": pending["delivery_id"],
            "user_id": str(row["owner_key"]).partition(":")[2],
            "name": row.get("title"),
            "query": row.get("query"),
            "module": module,
            "module_label": entity_label(module, 2),
            "frequency": row.get("frequency"),
            "channels": [c for c in row.get("channels") or [] if c in CHANNELS],
            "total": pending["total"],
            "records": pending["records"],
        }

    def _finish(self, row: dict[str, Any], ids: list[str], **update: Any) -> None:
        self._mark(row["item_id"], ids)
        self.saved.update_one(
            {"_id": row["_id"]},
            {"$set": {
                "last_checked": now(), **update, "pending": None, "failures": 0, "last_error": None,
                "claimed_until": None, "next_run": now() + EVERY.get(row.get("frequency"), EVERY["daily"]),
            }},
        )

    def _failed(self, row: dict[str, Any], error: str) -> None:
        """Try again later, waiting longer each time (15 min ... 1 day)."""
        failures = int(row.get("failures") or 0) + 1
        wait = min(timedelta(minutes=15 * 2 ** min(failures - 1, 7)), timedelta(days=1))
        self.saved.update_one(
            {"_id": row["_id"]},
            {"$set": {
                "failures": failures, "last_error": error[:120], "claimed_until": None,
                "next_run": now() + wait,
            }},
        )
        log_event("alert_failed", level=logging.WARNING, alert=row["item_id"], error=error, failures=failures)

    def acknowledge(self, results: list[dict[str, Any]]) -> int:
        done = 0
        for item in results:
            row = self.saved.find_one({
                "item_id": str(item.get("alert_id")),
                "pending.delivery_id": str(item.get("delivery_id")),
            })
            if row is None:
                continue  # deleted, edited or already acknowledged
            done += 1
            status = item.get("status")
            if status == "failed":
                self._failed(row, str(item.get("error") or "delivery failed"))
                continue
            sent = {"last_notified": now()} if status == "sent" else {}
            if status == "gone":
                sent["active"] = False
            self._finish(row, row["pending"]["ids"], last_checked=row.get("last_checked"), **sent)
            metrics.incr(f"alerts_{status}")
        return done
