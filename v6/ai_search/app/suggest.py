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
from typing import Any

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

    projection = {"_id": 0, "title": 1, "company.is_supplier": 1, "metadata.verified": 1}
    for doc in collection.find({"entity_type": "company"}, projection):
        name = str(doc.get("title") or "").strip()
        if not name:
            continue
        company = doc.get("company") or {}
        kind = "supplier" if company.get("is_supplier") else "company"
        verified = bool((doc.get("metadata") or {}).get("verified"))
        index.companies.append(_Entry(name, _words(name), 1 if verified else 0, kind))

    seen = set()
    for doc in collection.find({"entity_type": "product"}, {"_id": 0, "title": 1}):
        name = str(doc.get("title") or "").strip()
        key = name.casefold()
        if not name or key in seen:
            continue
        seen.add(key)
        index.products.append(_Entry(name, _words(name), 0, "product"))
    return index


def _index(collection: Any) -> _Index:
    key = id(collection)
    current = _cache.get(key)
    if current and time.monotonic() - current.built_at < REFRESH_SECONDS:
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


def clear_cache() -> None:
    _cache.clear()


def _item(text: str, label: str, kind: str, meta: str = "") -> dict[str, str]:
    return {"text": text, "label": label, "kind": kind, "meta": meta}


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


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
