"""Type-ahead suggestions for the chat box.

Built from live `search_documents` (job titles with open counts, job cities,
company / supplier names, product titles) and cached in memory, so a
keystroke never scans MongoDB. Professionals are never suggested (privacy and
volume). Nothing here calls the LLM.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .evidence import parse_date

REFRESH_SECONDS = 15 * 60
MAX_JOB_TITLES = 4000
MAX_CITIES = 600

_WORD_RE = re.compile(r"[a-z0-9&]+")

# Leading words people type before the thing they want. Kept as typed and
# put back in front of the completion.
_SEARCH_PREFIX_RE = re.compile(
    r"^(?P<prefix>(?:please\s+)?(?:(?:find|show|search(?:\s+for)?|get|list|any|"
    r"looking\s+for|i\s+(?:need|want)|i'?m\s+looking\s+for)\s+(?:me\s+)?)?)(?P<rest>.*)$",
    re.I,
)
_POST_PREFIX_RE = re.compile(
    r"^(?P<prefix>(?:please\s+)?(?:post|create|draft|write)\s+(?:a\s+)?job\s+"
    r"(?:post\s+)?(?:for|as)\s+(?:an?\s+)?)(?P<rest>.*)$",
    re.I,
)
_HIRE_PREFIX_RE = re.compile(
    r"^(?P<prefix>(?:i\s+want\s+to\s+|i\s+need\s+to\s+)?hire\s+(?:an?\s+)?)(?P<rest>.*)$",
    re.I,
)
_IN_RE = re.compile(r"^(?P<head>.+?)\s+(?:in|at|near)\s+(?P<place>[^,]*)$", re.I)
_TRAILING_ENTITY_RE = re.compile(r"\s+(?:jobs?|vacanc(?:y|ies)|openings?)$", re.I)


def _words(value: str) -> list[str]:
    return _WORD_RE.findall(value.casefold())


def _matches(tokens: list[str], words: list[str]) -> bool:
    """Every typed token is the start of some word; the last one may be partial."""
    return all(any(w.startswith(t) for w in words) for t in tokens)


@dataclass
class _Entry:
    name: str
    words: list[str]
    count: int = 0
    kind: str = "job"


@dataclass
class _Index:
    jobs: list[_Entry] = field(default_factory=list)
    cities: list[_Entry] = field(default_factory=list)
    companies: list[_Entry] = field(default_factory=list)
    products: list[_Entry] = field(default_factory=list)
    articles: list[_Entry] = field(default_factory=list)
    events: list[_Entry] = field(default_factory=list)
    roles: list[_Entry] = field(default_factory=list)
    suppliers: list[_Entry] = field(default_factory=list)  # by what they supply
    # (title, city, open jobs) and (company, city, open jobs), largest first.
    job_cities: list[tuple[str, str, int]] = field(default_factory=list)
    company_jobs: list[tuple[str, str, int]] = field(default_factory=list)
    built_at: float = 0.0


_cache: dict[int, _Index] = {}
_lock = threading.Lock()


def _aggregate(collection: Any, pipeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        return list(collection.aggregate(pipeline, maxTimeMS=15000))
    except TypeError:  # test doubles without maxTimeMS
        return list(collection.aggregate(pipeline))


def _build(collection: Any) -> _Index:
    index = _Index(built_at=time.monotonic())
    seen: set[str] = set()
    for row in _aggregate(collection, [
        {"$match": {"entity_type": "job"}},
        {"$group": {"_id": "$title", "n": {"$sum": 1}}},
        {"$sort": {"n": -1}},
        {"$limit": MAX_JOB_TITLES},
    ]):
        name = str(row.get("_id") or "").strip()
        key = name.casefold()
        if not name or key in seen or len(name) > 80:
            continue
        seen.add(key)
        index.jobs.append(_Entry(name, _words(name), int(row.get("n") or 0), "job"))

    seen = set()
    for row in _aggregate(collection, [
        {"$match": {"entity_type": "job"}},
        {"$group": {"_id": "$location.city", "n": {"$sum": 1}}},
        {"$sort": {"n": -1}},
        {"$limit": MAX_CITIES},
    ]):
        raw = row.get("_id")
        if not isinstance(raw, str):
            continue
        # Stored values look like "Dubai - United Arab Emirates"; keep the city.
        name = raw.split(" - ")[0].strip()
        key = name.casefold()
        if not name or key in seen or len(name) > 40:
            continue
        seen.add(key)
        index.cities.append(_Entry(name, _words(name), int(row.get("n") or 0), "city"))

    projection = {
        "_id": 0, "title": 1, "company.is_supplier": 1, "metadata.verified": 1,
        "company.supplier_categories.name": 1,
    }
    supplies: dict[str, int] = {}
    for doc in collection.find({"entity_type": "company"}, projection):
        name = str(doc.get("title") or "").strip()
        if not name:
            continue
        company = doc.get("company") or {}
        kind = "supplier" if company.get("is_supplier") else "company"
        for category in company.get("supplier_categories") or []:
            supplied = category.get("name") if isinstance(category, dict) else None
            if isinstance(supplied, str) and 0 < len(supplied.strip()) <= 60:
                supplies[supplied.strip()] = supplies.get(supplied.strip(), 0) + 1
        verified = bool((doc.get("metadata") or {}).get("verified"))
        index.companies.append(_Entry(name, _words(name), 1 if verified else 0, kind))

    index.suppliers = [
        _Entry(name, _words(name), count, "supplier")
        for name, count in sorted(supplies.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    seen = set()
    for doc in collection.find({"entity_type": "product"}, {"_id": 0, "title": 1}):
        name = str(doc.get("title") or "").strip()
        key = name.casefold()
        if not name or key in seen:
            continue
        seen.add(key)
        index.products.append(_Entry(name, _words(name), 0, "product"))
    _build_groups(collection, index)
    return index


def _city(value: Any) -> str:
    return value.split(" - ")[0].split(",")[0].strip() if isinstance(value, str) else ""


def _build_groups(collection: Any, index: _Index) -> None:
    """Data for grouped suggestions. Never contains a person's name."""
    for entity, sort_key, target in (
        ("article", "metadata.created_at", index.articles),
        ("event", "start_datetime", index.events),
    ):
        seen: set[str] = set()
        query: dict[str, Any] = {"entity_type": entity}
        if entity == "event":
            query["is_live"] = True
        fields = {"_id": 0, "title": 1, "end_datetime": 1}
        now = datetime.now(timezone.utc)
        for doc in collection.find(query, fields).sort([(sort_key, -1)]).limit(3000):
            # is_live was decided when the record was migrated.
            ends = parse_date(doc.get("end_datetime"))
            if ends and ends < now:
                continue
            name = str(doc.get("title") or "").strip()
            if name and name.casefold() not in seen and len(name) <= 140:
                seen.add(name.casefold())
                target.append(_Entry(name, _words(name), 0, entity))
    # Professionals are only suggested as roles.
    for row in _aggregate(collection, [
        {"$match": {"entity_type": "professional"}},
        {"$group": {"_id": "$professional.job_role.name", "n": {"$sum": 1}}},
        {"$sort": {"n": -1}},
        {"$limit": 1500},
    ]):
        name = row.get("_id")
        if isinstance(name, str) and name.strip() and len(name) <= 80:
            index.roles.append(_Entry(name.strip(), _words(name), int(row.get("n") or 0), "professional"))
    # Confidential listings are left out: the employer's name must not lead
    # to them.
    visible = {
        "entity_type": "job",
        "metadata.is_confidential": {"$ne": True},
        "metadata.hide_company_details": {"$ne": True},
    }
    for match, path, target in (
        ({"entity_type": "job"}, "$title", index.job_cities),
        (visible, "$company.name", index.company_jobs),
    ):
        for row in _aggregate(collection, [
            {"$match": match},
            {"$group": {"_id": {"name": path, "city": "$location.city"}, "n": {"$sum": 1}}},
            {"$sort": {"n": -1}},
            {"$limit": 6000},
        ]):
            key = row.get("_id") or {}
            name, city = key.get("name"), _city(key.get("city"))
            if isinstance(name, str) and name.strip() and city:
                target.append((name.strip(), city, int(row.get("n") or 0)))


def _index(collection: Any) -> _Index:
    key = id(collection)
    current = _cache.get(key)
    if current and time.monotonic() - current.built_at < REFRESH_SECONDS:
        return current
    if current:
        # Keep answering from the old index while one thread refreshes it.
        if key not in _refreshing:
            _refreshing.add(key)
            threading.Thread(target=_refresh, args=(collection, key), daemon=True).start()
        return current
    with _lock:
        current = _cache.get(key)
        if current and time.monotonic() - current.built_at < REFRESH_SECONDS:
            return current
        try:
            current = _build(collection)
        except Exception:
            # Keep serving the old index (or nothing) if MongoDB is busy.
            current = current or _Index(built_at=time.monotonic())
        _cache[key] = current
        return current


_refreshing: set[int] = set()


def _refresh(collection: Any, key: int) -> None:
    try:
        _cache[key] = _build(collection)
    except Exception:
        # Try again after the next interval instead of on every keystroke.
        if key in _cache:
            _cache[key].built_at = time.monotonic()
    finally:
        _refreshing.discard(key)


def clear_cache() -> None:
    _cache.clear()


def _item(text: str, label: str, kind: str, meta: str = "") -> dict[str, str]:
    return {"text": text, "label": label, "kind": kind, "meta": meta}


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def related_titles(collection: Any, keywords: list[str], limit: int = 3) -> list[str]:
    """Titles with open jobs that share a word with ``keywords``."""
    wanted = [w for k in keywords for w in _words(str(k)) if len(w) >= 3]
    if not wanted:
        return []
    hits = [
        (sum(any(w.startswith(t) for w in e.words) for t in wanted), e.count, e.name)
        for e in _index(collection).jobs
    ]
    hits = sorted((h for h in hits if h[0]), key=lambda h: (-h[0], -h[1], h[2]))
    return [name for _, _, name in hits[:limit]]


def suggest(collection: Any, query: str, limit: int = 7) -> list[dict[str, str]]:
    raw = " ".join(query.split())[:120]
    if len(raw.strip()) < 2:
        return []
    index = _index(collection)

    mode = "search"
    match = _POST_PREFIX_RE.match(raw) or _HIRE_PREFIX_RE.match(raw)
    if match:
        mode = "post"
    else:
        match = _SEARCH_PREFIX_RE.match(raw)
    prefix = match.group("prefix") if match else ""
    rest = (match.group("rest") if match else raw).strip()
    if not rest:
        return []

    out: list[dict[str, str]] = []
    texts: set[str] = set()

    def add(item: dict[str, str]) -> None:
        key = item["text"].casefold()
        if key not in texts and len(out) < limit:
            texts.add(key)
            out.append(item)

    # "<role> in <partial city>" -> complete the city.
    place = _IN_RE.match(rest)
    if place and mode == "search":
        head = _TRAILING_ENTITY_RE.sub("", place.group("head")).strip()
        head_tokens = _words(head)
        role = next((e for e in index.jobs if _matches(head_tokens, e.words)), None) if head_tokens else None
        role_name = role.name if role else head
        typed = _words(place.group("place"))
        for city in index.cities:
            if typed and not _matches(typed, city.words):
                continue
            text = f"{prefix}{role_name} jobs in {city.name}"
            add(_item(text, f"{role_name} jobs in {city.name}", "job", _plural(city.count, "open job") + " in the city"))
            if len(out) >= limit:
                break
        return out

    tokens = _words(_TRAILING_ENTITY_RE.sub("", rest))
    if not tokens:
        return []

    jobs = [e for e in index.jobs if _matches(tokens, e.words)][: 4 if mode == "search" else limit]
    for entry in jobs:
        if mode == "post":
            text = f"{prefix}{entry.name}"
            add(_item(text, f"Post a job for {entry.name}", "post", "Draft with AI"))
        else:
            add(_item(f"{prefix}{entry.name} jobs", f"{entry.name} jobs", "job", _plural(entry.count, "open job")))
    if mode == "post":
        return out

    # Companies whose name starts with what was typed rank first.
    companies = [e for e in index.companies if _matches(tokens, e.words)]
    companies.sort(key=lambda e: (not e.words[:1] or not e.words[0].startswith(tokens[0]), -e.count, len(e.name)))
    for entry in companies[:2]:
        meta = "Supplier" if entry.kind == "supplier" else "Company"
        if entry.count:
            meta += " · Verified"
        add(_item(f"{prefix}{entry.name}", entry.name, entry.kind, meta))

    products = [e for e in index.products if _matches(tokens, e.words)]
    products.sort(key=lambda e: len(e.name))
    for entry in products[:2]:
        add(_item(f"{prefix}{entry.name}", entry.name, "product", "Marketplace"))
    return out


GROUP_LABELS = {
    "suggested": "Suggested searches",
    "company": "Companies",
    "job": "Jobs",
    "professional": "Professionals",
    "product": "Products",
    "article": "Articles",
    "event": "Events",
}


def suggest_groups(collection: Any, query: str, per_group: int = 3) -> list[dict[str, Any]]:
    """Suggestions by module. Every item leads to records that exist."""
    raw = " ".join(query.split())[:120]
    if len(raw) < 2 or _POST_PREFIX_RE.match(raw) or _HIRE_PREFIX_RE.match(raw):
        return []
    match = _SEARCH_PREFIX_RE.match(raw)
    rest = (match.group("rest") if match else raw).strip()
    typed = _words(rest)
    if not typed:
        return []
    index = _index(collection)
    place = _IN_RE.match(rest)
    head = _words(_TRAILING_ENTITY_RE.sub("", place.group("head"))) if place else _words(
        _TRAILING_ENTITY_RE.sub("", rest)
    )
    where = _words(place.group("place")) if place else []
    if not head:
        return []

    def pick(entries: list[_Entry], limit: int = per_group) -> list[_Entry]:
        # Names that begin with the typed text, then the most used, then the
        # shortest.
        found = [e for e in entries if _matches(typed, e.words)]
        found.sort(key=lambda e: (not e.words[0].startswith(typed[0]), -e.count, len(e.name)))
        return found[:limit]

    groups: dict[str, list[dict[str, str]]] = {}

    def add(group: str, text: str, meta: str = "", kind: str | None = None) -> None:
        rows = groups.setdefault(group, [])
        if all(row["text"].casefold() != text.casefold() for row in rows):
            rows.append(_item(text, text, kind or group, meta))

    companies = pick(index.companies)
    for entry in companies:
        add("company", entry.name, "Verified" if entry.count else "",
            "supplier" if entry.kind == "supplier" else "company")
    if place:
        cities = [
            (t, c, n) for t, c, n in index.job_cities
            if _matches(head, _words(t)) and (not where or _matches(where, _words(c)))
        ]
        for title, city, count in cities[:per_group + 1]:
            add("job", f"{title} jobs in {city}", _plural(count, "open job"))
    else:
        for entry in pick(index.jobs):
            add("job", f"{entry.name} jobs", _plural(entry.count, "open job"))
    for entry in pick(index.roles):
        add("professional", f"{entry.name} professionals", _plural(entry.count, "profile"))
    for entry in pick(index.products):
        add("product", entry.name)
    for entry in pick(index.articles, 2):
        add("article", entry.name)
    for entry in pick(index.events, 2):
        add("event", entry.name)

    if not place:
        for name, city, count in [
            row for row in index.company_jobs
            if _words(row[0])[:1] and _words(row[0])[0].startswith(typed[0])
            and _matches(typed, _words(row[0]))
        ][:2]:
            add("suggested", f"{name} jobs in {city}", _plural(count, "open job"), "job")
        roles = [row for row in index.job_cities if _matches(typed, _words(row[0]))][:2]
        for title, city, count in roles:
            add("suggested", f"{title} jobs in {city}", _plural(count, "open job"), "job")
        if roles:
            add("suggested", f"Companies hiring {roles[0][0]}", "", "company")
    order = ("suggested", "company", "job", "professional", "product", "article", "event")
    return [
        {"module": name, "label": GROUP_LABELS[name], "items": groups[name]}
        for name in order if groups.get(name)
    ]

