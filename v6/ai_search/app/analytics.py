"""Search events and the internal report built from them.

``ai_search_events``  one document per event, deleted after the retention time
``ai_search_daily``   totals per day, module and country; no personal data, kept

Events are queued in memory and written by one background thread, so a search
never waits for them (and never fails because of them); when MongoDB cannot
keep up, events are dropped and the visitor notices nothing.

Privacy: guest sessions are stored as a one-way hash (the session id itself
gives access to that guest's history), e-mail addresses and phone numbers are
removed from query text, and only the listed properties are accepted.
"""

from __future__ import annotations

import hashlib
import logging
import queue
import re
import threading
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from pymongo import ASCENDING, DESCENDING
from pymongo.collection import Collection

from .answers import show_words
from .config import settings
from .observability import log_event, metrics

# Recorded by the service itself, from what it really did.
SERVER_EVENTS = {
    "search_submitted", "search_completed", "search_failed", "module_selected", "show_more",
    "infinite_scroll", "filter_applied", "filter_removed", "comparison_started", "search_saved",
    "alert_created", "suggestion_selected",
}
# Things only the browser knows.
CLIENT_EVENTS = {"result_clicked", "result_opened", "search_abandoned"}
EVENT_TYPES = SERVER_EVENTS | CLIENT_EVENTS

_CONTACT_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|(?:\+|00)?\d[\d\s().-]{7,}\d")
QUEUE_MAX = 5000
BATCH = 200
CACHE_SECONDS = 300
# Fewer events than this say nothing: no trend, no recommendation.
MIN_SEARCHES = 5
MIN_VISITORS = 3
MIN_TREND = 20
FEW = 2


def visitor_hash(owner: str | None) -> str | None:
    return hashlib.sha256(f"hoz-search:{owner}".encode()).hexdigest()[:24] if owner else None


def clean_query(text: Any) -> str:
    return " ".join(_CONTACT_RE.sub("…", str(text or "")).split())[:200]


class Tracker:
    def __init__(self, events: Collection, daily: Collection, *, enabled: bool = True):
        self.events, self.daily, self.enabled = events, daily, enabled
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=QUEUE_MAX)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._cache: dict[tuple, tuple[float, dict[str, Any]]] = {}

    def ensure_indexes(self) -> None:
        self.events.create_index([("type", ASCENDING), ("at", DESCENDING)], name="idx_events_type_at")
        self.events.create_index([("visitor", ASCENDING), ("at", DESCENDING)], name="idx_events_visitor_at")
        self.events.create_index(
            [("expires_at", ASCENDING)], expireAfterSeconds=0, name="idx_events_expires"
        )
        self.daily.create_index([("day", ASCENDING)], name="idx_daily_day")

    # -- writing ------------------------------------------------------------

    def record(self, kind: str, *, owner: str | None = None, **fields: Any) -> None:
        """Queue one event. Never raises and never blocks."""
        if not self.enabled or kind not in EVENT_TYPES:
            return
        at = datetime.now(timezone.utc)
        event = {
            "event_id": uuid4().hex, "type": kind, "at": at,
            "user_id": owner.partition(":")[2] if owner and owner.startswith("user:") else None,
            "visitor": visitor_hash(owner),
            "expires_at": at + timedelta(days=max(1, settings.analytics_retention_days)),
            **{k: v for k, v in fields.items() if v not in (None, "", [], {})},
        }
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            metrics.incr("analytics_dropped")
            return
        if self._thread is None or not self._thread.is_alive():
            with self._lock:
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._work, name="search-analytics", daemon=True)
                    self._thread.start()

    def _work(self) -> None:
        while True:
            try:
                first = self._queue.get(timeout=30)
            except queue.Empty:
                return  # started again by the next event
            batch = [first]
            time.sleep(0.2)  # let a burst arrive together
            while len(batch) < BATCH:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            try:
                self._write(batch)
            except Exception as exc:
                metrics.incr("analytics_failed", len(batch))
                log_event("analytics_write_failed", level=logging.WARNING, error=type(exc).__name__)
            finally:
                for _ in batch:
                    self._queue.task_done()

    def flush(self) -> None:
        """Wait until everything queued is stored (tests, shutdown)."""
        self._queue.join()

    def _write(self, batch: list[dict[str, Any]]) -> None:
        self.events.insert_many([dict(e) for e in batch], ordered=False)
        totals: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for event in batch:
            key = (event["at"].date().isoformat(), event.get("module") or "none", event.get("country") or "unknown")
            row = totals[key]
            row[event["type"]] += 1
            if event["type"] == "search_completed":
                row["results"] += int(event.get("results") or 0)
                row["zero"] += int(not event.get("results"))
        for key, row in totals.items():  # one per module and country in the batch
            self.daily.update_one(
                {"_id": "|".join(key)},
                {"$inc": dict(row), "$setOnInsert": {"day": key[0], "module": key[1], "country": key[2]}},
                upsert=True,
            )

    # -- one chat turn --------------------------------------------------------

    def turn(self, turn: Any) -> None:
        """Events of a finished chat turn, from its real outcome."""
        if not self.enabled:
            return
        response, options, state = turn.response, turn.options or {}, turn.state
        owner = turn.history_key
        searched = state.get("location") or {}
        visitor = turn.near or {}
        explicit = searched.get("city") or searched.get("country")
        base = {
            "owner": owner, "conversation_id": turn.conversation_id,
            "search_id": response.get("search_id") or state.get("search_id"),
            "module": response.get("module"),
            "city": searched.get("city") if explicit else visitor.get("city"),
            "country": searched.get("country") if explicit else visitor.get("country"),
            "place": "search" if explicit else "visitor" if visitor else None,
        }
        operation = options.get("operation") if turn.silent else None
        origin = options.get("origin")
        if origin == "suggestion":
            self.record("suggestion_selected", **base, query=clean_query(turn.user_message))
        if operation == "more":
            self.record("infinite_scroll" if origin == "scroll" else "show_more", **base,
                        results=len(response.get("results") or []))
            return
        if turn.action == "compare":
            comparison = response.get("comparison")
            if comparison:
                self.record("comparison_started", **{**base, "module": comparison.get("entity")},
                            results=len(comparison.get("ids") or []))
            return
        if operation == "set_module":
            self.record("module_selected", **base)
        changed = sorted((options.get("filters") or {})) + (["location"] if options.get("location") else [])
        if operation in {"set_filters", "set_scope"} and changed:
            self.record("filter_applied", **base, filters=changed)
        removed = options.get("remove_filters") or (["all"] if operation == "clear_filters" else [])
        if removed:
            self.record("filter_removed", **base, filters=list(removed))
        if turn.action not in {"search", "more"}:
            return
        transition = state.get("last_transition") or {}
        fresh = not operation and bool(transition.get("is_new_search"))
        if not operation:
            self.record("search_submitted", **base, query=clean_query(turn.user_message))
        filters = state.get("filters") or {}
        topic = [str(v) for k in ("level", "department", "industry", "category", "supplier_category")
                 for v in ([filters[k]] if isinstance(filters.get(k), str) else [])]
        # A list of loosely related records is not a result.
        totals = response.get("pagination") or {}
        partial = bool((state.get("totals") or {}).get("partial"))
        self.record(
            "search_completed", **base,
            query=clean_query(state.get("original_query") or turn.user_message),
            topic=clean_query(show_words([*topic, *(state.get("keywords") or [])])).casefold(),
            category=next(iter(topic), None),
            filters=[f["key"] for f in response.get("applied_filters") or [] if f["key"] != "location"],
            results=0 if partial else int(totals.get("total") or 0),
            related=len(response.get("related_results") or []) or (int(totals.get("total") or 0) if partial else 0),
            refinement=not fresh,
            ms=round((time.perf_counter() - turn.started) * 1000),
        )

    # -- suggestions ------------------------------------------------------------

    def recent_clicks(self, owner: str | None, since: datetime | None, limit: int = 20) -> list[str]:
        """Records this visitor opened, newest first."""
        visitor = visitor_hash(owner)
        if not visitor:
            return []
        query: dict[str, Any] = {"visitor": visitor, "type": "result_clicked"}
        if since:
            query["at"] = {"$gt": since}
        rows = self.events.find(query, {"entity_id": 1}).sort([("at", DESCENDING)]).limit(limit)
        return list(dict.fromkeys(row["entity_id"] for row in rows if row.get("entity_id")))

    def popular_topics(self, country: str | None, days: int = 30, limit: int = 40) -> list[tuple[str, str]]:
        """(topic, module) searched by several different visitors."""
        key = ("popular", country)
        cached = self._cache.get(key)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1]["rows"]
        match: dict[str, Any] = {
            "type": "search_completed", "refinement": False, "results": {"$gt": 0},
            "at": {"$gte": datetime.now(timezone.utc) - timedelta(days=days)},
        }
        if country:
            match["country"] = country
        rows = [
            (r["_id"]["topic"], r["_id"].get("module") or "job")
            for r in self.events.aggregate([
                {"$match": match},
                {"$group": {"_id": {"topic": "$topic", "module": "$module"}, "n": {"$sum": 1},
                            "visitors": {"$addToSet": "$visitor"}}},
                {"$sort": {"n": -1}}, {"$limit": 200},
            ])
            if (r["_id"] or {}).get("topic") and len([v for v in r["visitors"] if v]) >= MIN_VISITORS
        ][:limit]
        self._cache[key] = (time.monotonic(), {"rows": rows})
        return rows

    # -- the internal report ------------------------------------------------------

    def report(
        self, start: date, end: date, *, country: str | None = None, module: str | None = None,
        titles: Any = None,
    ) -> dict[str, Any]:
        key = (start, end, country, module)
        cached = self._cache.get(key)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1]
        data = Report(self.events, self.daily, start, end, country, module, titles).build()
        if len(self._cache) > 200:
            self._cache.clear()
        self._cache[key] = (time.monotonic(), data)
        return data


def _rate(part: float, whole: float) -> float | None:
    return round(part / whole, 4) if whole else None


class Report:
    """All numbers are counted from stored events; nothing is estimated."""

    def __init__(self, events, daily, start, end, country, module, titles):
        self.events, self.daily, self.titles = events, daily, titles
        self.start, self.end, self.country, self.module = start, end, country, module

    def _match(self, kind: Any, start: date | None = None, end: date | None = None, **extra) -> dict[str, Any]:
        first = datetime.combine(start or self.start, datetime.min.time(), timezone.utc)
        last = datetime.combine(end or self.end, datetime.min.time(), timezone.utc) + timedelta(days=1)
        match: dict[str, Any] = {"type": kind, "at": {"$gte": first, "$lt": last}, **extra}
        if self.country:
            match["country"] = self.country
        if self.module:
            match["module"] = self.module
        return match

    def _group(self, match: dict[str, Any], by: Any, limit: int = 0, **sums: Any) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = [
            {"$match": match}, {"$group": {"_id": by, "n": {"$sum": 1}, **sums}}, {"$sort": {"n": -1}},
        ]
        if limit:
            steps.append({"$limit": limit})
        return list(self.events.aggregate(steps, allowDiskUse=True))

    def _searches(self, start: date | None = None, end: date | None = None, by: Any = None, limit: int = 0):
        zero = {"$sum": {"$cond": [{"$eq": ["$results", 0]}, 1, 0]}}
        few = {"$sum": {"$cond": [{"$and": [{"$gt": ["$results", 0]}, {"$lte": ["$results", FEW]}]}, 1, 0]}}
        return self._group(
            self._match("search_completed", start, end), by, limit,
            zero=zero, few=few, results={"$sum": "$results"}, ms={"$avg": "$ms"},
            refined={"$sum": {"$cond": ["$refinement", 1, 0]}},
        )

    def build(self) -> dict[str, Any]:
        days = (self.end - self.start).days + 1
        before = (self.start - timedelta(days=days), self.start - timedelta(days=1))
        clicked = {r["_id"] for r in self._group(self._match("result_clicked"), "$search_id") if r["_id"]}
        opened: dict[str, int] = defaultdict(int)
        for row in self._group(self._match("result_clicked"), "$module"):
            opened[str(row["_id"])] = row["n"]
        topics = self._topics(clicked)
        modules = self._modules(clicked)
        overview = self._overview(clicked, before)
        places = self._places(before)
        return {
            "range": {"from": self.start.isoformat(), "to": self.end.isoformat(), "days": days,
                      "country": self.country, "module": self.module},
            "overview": overview,
            "popular": self._popular(topics),
            "zero_results": sorted((t for t in topics if t["zero"]), key=lambda t: -t["zero"])[:50],
            "low_results": sorted((t for t in topics if t["few"]), key=lambda t: -t["few"])[:30],
            "relevance": {
                "low_engagement": [
                    t for t in topics if t["searches"] >= MIN_SEARCHES and t["average_results"] > FEW
                    and (t["click_rate"] or 0) < 0.1
                ][:30],
                "profile_views": opened.get("professional", 0),
                "job_views": opened.get("job", 0),
                **self._reformulated(clicked),
            },
            "modules": modules,
            "locations": places,
            "trend": self._trend(),
            "coverage": self._coverage(topics),
            "recommendations": self._recommendations(overview, modules, topics),
            "filters_used": [
                {"filter": r["_id"], "count": r["n"]} for r in self.events.aggregate([
                    {"$match": self._match("search_completed")}, {"$unwind": "$filters"},
                    {"$group": {"_id": "$filters", "n": {"$sum": 1}}}, {"$sort": {"n": -1}}, {"$limit": 15},
                ])
            ],
            "countries": [
                r["_id"] for r in self.events.aggregate([
                    {"$match": {"type": "search_completed", "country": {"$ne": None}}},
                    {"$group": {"_id": "$country", "n": {"$sum": 1}}}, {"$sort": {"n": -1}}, {"$limit": 100},
                ])
            ],
            "minimums": {"searches": MIN_SEARCHES, "visitors": MIN_VISITORS, "trend": MIN_TREND},
        }

    def _count(self, kind: str, start: date | None = None, end: date | None = None, **extra) -> int:
        return self.events.count_documents(self._match(kind, start, end, **extra))

    def _overview(self, clicked: set, before: tuple[date, date]) -> dict[str, Any]:
        row = (self._searches() or [{}])[0]
        earlier = (self._searches(*before) or [{}])[0]
        searches, shown = int(row.get("n") or 0), self._distinct("search_id")
        abandoned = self._distinct_of("search_abandoned", "search_id")
        found = self._distinct("search_id", results={"$gt": 0})
        return {
            "searches": searches,
            "searches_before": int(earlier.get("n") or 0),
            "visitors": self._distinct("visitor"),
            "zero": int(row.get("zero") or 0),
            "zero_rate": _rate(row.get("zero") or 0, searches),
            "zero_rate_before": _rate(earlier.get("zero") or 0, earlier.get("n") or 0),
            "average_results": round((row.get("results") or 0) / searches, 1) if searches else None,
            "average_ms": round(row["ms"]) if row.get("ms") else None,
            "failed": self._count("search_failed"),
            "click_rate": _rate(len(clicked), shown),
            "abandonment": _rate(abandoned, found),
            "filter_usage": _rate(self._count("search_completed", filters={"$exists": True}), searches),
            "refinements": int(row.get("refined") or 0),
            "refinement_rate": _rate(row.get("refined") or 0, searches),
            "comparisons": self._count("comparison_started"),
            "saved": self._count("search_saved"),
            "alerts": self._count("alert_created"),
            "suggestions": self._count("suggestion_selected"),
            "more": self._count("show_more") + self._count("infinite_scroll"),
        }

    def _distinct(self, field: str, **extra: Any) -> int:
        return self._distinct_of("search_completed", field, **extra)

    def _distinct_of(self, kind: str, field: str, **extra: Any) -> int:
        rows = list(self.events.aggregate([
            {"$match": self._match(kind, **extra)}, {"$group": {"_id": f"${field}"}},
        ], allowDiskUse=True))
        return len([r for r in rows if r["_id"]])

    def _topics(self, clicked: set) -> list[dict[str, Any]]:
        """What was searched, per wording, module and searched place."""
        rows = self._group(
            self._match("search_completed", refinement=False),
            {"topic": "$topic", "module": "$module"}, 1000,
            zero={"$sum": {"$cond": [{"$eq": ["$results", 0]}, 1, 0]}},
            few={"$sum": {"$cond": [{"$and": [{"$gt": ["$results", 0]}, {"$lte": ["$results", FEW]}]}, 1, 0]}},
            results={"$sum": "$results"}, ids={"$addToSet": "$search_id"},
            visitors={"$addToSet": "$visitor"}, cities={"$addToSet": "$city"},
            countries={"$addToSet": "$country"}, example={"$first": "$query"}, last={"$max": "$at"},
        )
        out = []
        for row in rows:
            topic = (row["_id"] or {}).get("topic")
            out.append({
                "query": topic or row.get("example"), "example": row.get("example"), "topic": topic,
                "module": (row["_id"] or {}).get("module"), "searches": row["n"],
                "visitors": len([v for v in row["visitors"] if v]),
                "zero": row["zero"], "few": row["few"], "average_results": round(row["results"] / row["n"], 1),
                "click_rate": _rate(len(clicked & set(row["ids"])), len(row["ids"])),
                "places": sorted(p for p in [*row["cities"], *(row["countries"] if not any(row["cities"]) else [])] if p)[:4],
                "last": row["last"].isoformat() if row.get("last") else None,
            })
        return out

    def _popular(self, topics: list[dict[str, Any]]) -> dict[str, Any]:
        def top(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{"name": t["query"], "count": t["searches"], "module": t["module"]} for t in rows if t["query"]][:20]

        words: dict[str, int] = defaultdict(int)
        for topic in topics:
            for word in set((topic["topic"] or "").split()):
                if len(word) > 2:
                    words[word] += topic["searches"]
        companies: dict[str, int] = {
            str(r["_id"]): r["n"] for r in self._group(self._match("result_clicked", module="company"), "$entity_id", 20)
            if r["_id"]
        } if self.module in {None, "company"} else {}
        names = self.titles(list(companies)) if self.titles and companies else {}
        return {
            "queries": top(topics),
            "job_titles": top([t for t in topics if t["module"] == "job"]),
            "companies": [
                {"name": names[key], "count": n, "module": "company"} for key, n in companies.items() if names.get(key)
            ],
            "keywords": [
                {"name": w, "count": n} for w, n in sorted(words.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
            ],
            "categories": [
                {"name": r["_id"], "count": r["n"]}
                for r in self._group(self._match("search_completed", category={"$exists": True}), "$category", 20)
            ],
        }

    def _modules(self, clicked: set) -> list[dict[str, Any]]:
        ids = {
            str(r["_id"]): set(r["ids"]) for r in self._group(
                self._match("search_completed"), "$module", ids={"$addToSet": "$search_id"})
        }
        return [
            {
                "module": str(r["_id"] or "none"), "searches": r["n"], "zero_rate": _rate(r["zero"], r["n"]),
                "average_results": round(r["results"] / r["n"], 1), "average_ms": round(r["ms"]) if r["ms"] else None,
                "click_rate": _rate(len(clicked & ids.get(str(r["_id"]), set())), len(ids.get(str(r["_id"]), ()))),
            }
            for r in self._searches(by="$module")
        ]

    def _places(self, before: tuple[date, date]) -> dict[str, Any]:
        def rows(field: str) -> list[dict[str, Any]]:
            past = {r["_id"]: r["n"] for r in self._searches(*before, by=f"${field}")}
            out = []
            for r in self._searches(by=f"${field}", limit=31):
                if not r["_id"]:
                    continue
                was = past.get(r["_id"], 0)
                enough = r["n"] >= MIN_TREND and was >= MIN_TREND
                out.append({
                    "name": r["_id"], "searches": r["n"], "zero_rate": _rate(r["zero"], r["n"]),
                    "change": round((r["n"] - was) / was, 3) if enough else None,
                })
            return out[:30]

        return {"countries": rows("country"), "cities": rows("city")}

    def _trend(self) -> list[dict[str, Any]]:
        """Per day, from the daily totals (they outlive the single events)."""
        match: dict[str, Any] = {"day": {"$gte": self.start.isoformat(), "$lte": self.end.isoformat()}}
        if self.country:
            match["country"] = self.country
        if self.module:
            match["module"] = self.module
        found = {
            r["_id"]: r for r in self.daily.aggregate([
                {"$match": match},
                {"$group": {"_id": "$day", "searches": {"$sum": "$search_completed"}, "zero": {"$sum": "$zero"},
                            "clicks": {"$sum": "$result_clicked"}}},
            ])
        }
        out = []
        for offset in range((self.end - self.start).days + 1):
            day = (self.start + timedelta(days=offset)).isoformat()
            row = found.get(day) or {}
            out.append({"day": day, **{k: int(row.get(k) or 0) for k in ("searches", "zero", "clicks")}})
        return out

    def _reformulated(self, clicked: set) -> dict[str, Any]:
        """Conversations with several searches in a row and nothing opened."""
        rows = self._group(
            self._match("search_completed"), "$conversation_id", ids={"$addToSet": "$search_id"},
            queries={"$addToSet": "$query"},
        )
        several = [r for r in rows if len(r["queries"]) >= 3]
        stuck = [r for r in several if not clicked & set(r["ids"])]
        return {
            "conversations": len(rows), "repeated_reformulation": len(stuck),
            "repeated_reformulation_rate": _rate(len(stuck), len(rows)),
        }

    @staticmethod
    def _coverage(topics: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Demand without supply, only when several visitors showed it."""
        out = [
            {**t, "missing_rate": _rate(t["zero"] + t["few"], t["searches"])} for t in topics
            if t["topic"] and t["searches"] >= MIN_SEARCHES and t["visitors"] >= MIN_VISITORS
            and (t["zero"] + t["few"]) / t["searches"] >= 0.5
        ]
        return sorted(out, key=lambda t: -(t["zero"] + t["few"]))[:30]

    def _recommendations(self, overview, modules, topics) -> list[dict[str, str]]:
        """Rules over the numbers above. Each names the evidence it rests on."""
        out: list[dict[str, str]] = []

        def add(kind: str, text: str, evidence: str) -> None:
            out.append({"kind": kind, "text": text, "evidence": evidence})

        for t in self._coverage(topics)[:5]:
            where = f" in {', '.join(t['places'])}" if t["places"] else ""
            supply = {"job": "Invite employers to post", "company": "Add or invite companies for",
                      "product": "Add products or suppliers for", "event": "List events about",
                      "professional": "Attract professionals for", "article": "Publish an article about"}
            add("coverage", f"{supply.get(t['module'], 'Add records for')} “{t['query']}”{where}.",
                f"{t['searches']} searches by {t['visitors']} visitors, {t['zero']} without a result, "
                f"{t['few']} with {FEW} or fewer")
        for t in topics:
            if len(out) >= 10:
                break
            if t["searches"] >= MIN_TREND and t["visitors"] >= MIN_VISITORS and t["average_results"] > FEW and not t["click_rate"]:
                add("relevance", f"Review the results for “{t['query']}”: people see them but open none.",
                    f"{t['searches']} searches, {t['average_results']} results on average, no clicks")
        for m in modules:
            if m["searches"] >= MIN_TREND and (m["zero_rate"] or 0) >= 0.3:
                add("module", f"Check the {m['module']} data: many searches there find nothing.",
                    f"{round(m['zero_rate'] * 100)}% of {m['searches']} searches had no result")
        if overview["searches"] >= MIN_TREND and overview["failed"] / overview["searches"] >= 0.02:
            add("reliability", "Look at the search service logs: searches are failing.",
                f"{overview['failed']} failed searches")
        if overview["searches"] >= MIN_TREND and (overview["average_ms"] or 0) > 2500:
            add("speed", "Searches are slow; check MongoDB load and indexes.",
                f"{overview['average_ms']} ms on average")
        return out[:12]


def member_job_clicks(events: Collection, start: date, end: date, limit: int = 5000) -> list[dict[str, Any]]:
    """Which jobs members opened from search. Django counts how many applied."""
    first = datetime.combine(start, datetime.min.time(), timezone.utc)
    last = datetime.combine(end, datetime.min.time(), timezone.utc) + timedelta(days=1)
    rows = events.aggregate([
        {"$match": {"type": "result_clicked", "module": "job", "user_id": {"$ne": None}, "at": {"$gte": first, "$lt": last}}},
        {"$group": {"_id": {"user": "$user_id", "job": "$entity_id"}, "at": {"$min": "$at"}}},
        {"$sort": {"at": -1}}, {"$limit": limit},
    ])
    return [
        {"user_id": r["_id"]["user"], "job_id": str(r["_id"]["job"]).partition(":")[2], "at": r["at"].isoformat()}
        for r in rows if r["_id"].get("job")
    ]
