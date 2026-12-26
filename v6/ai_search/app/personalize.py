"""Start-screen suggestions for one visitor.

Signals, strongest first: what the member states (profile skills, industries,
saved searches), their role, what they recently searched and opened, their
place, and only then what is popular or new. Every suggestion is built from
the type-ahead index (suggest.py), so it always leads to records that exist
now; an interest without any current record simply gives no suggestion.

Only the visitor's own profile, saved searches, history and clicks are read,
each by its owner key. Guests get their place and general trends.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from . import suggest
from .evidence import all_texts
from .suggest import _item, _matches, _plural, _words

PER_SECTION = 4
# Words that say what kind of record is wanted, not what about.
KIND_WORDS = {
    "job", "jobs", "professional", "professionals", "company", "companies", "supplier", "suppliers",
    "product", "products", "event", "events", "article", "articles", "find", "show", "me", "in", "the",
    "for", "hiring", "vacancies", "vacancy", "candidates", "near", "all",
}


def _topic(text: str, places: set[str]) -> str:
    """"chef" from "Find chefs jobs in Dubai"."""
    return " ".join(w for w in _words(text) if w not in KIND_WORDS and w not in places)


class Visitor:
    """What is known about the visitor, strongest signal first."""

    def __init__(self, container: Any, owner: str | None, user_id: str | None, preferences: dict[str, Any]):
        self.role: str | None = None
        self.company: dict[str, Any] | None = None
        self.interests: list[str] = []  # stated: skills, industries, saved searches
        self.behaviour: list[str] = []  # recent searches and opened records
        self.recent: list[dict[str, Any]] = []
        repository, data = container.repository, container.user_data
        since = preferences.get("ignore_before")
        if since and since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        if user_id:
            for doc in repository.fetch_by_ids([f"professional:{user_id}", f"company:{user_id}"]):
                if doc.get("entity_type") == "professional":
                    role = ((doc.get("professional") or {}).get("job_role") or {}).get("name")
                    self.role = role.strip() if isinstance(role, str) and role.strip() else None
                    self.interests += all_texts(doc, "professional.skills.name")[:6]
                    self.interests += all_texts(doc, "professional.industries.name")[:3]
                elif doc.get("entity_type") == "company":
                    self.company = doc
                    self.interests += all_texts(doc, "company.supplier_categories.name")[:4]
            self.interests += [str(s.get("query") or "") for s in data.list_saved(str(owner))[:5]]
        for row in data.recent(owner, 8):
            at = row.get("searched_at")
            if isinstance(at, datetime) and since:
                at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
                if at <= since:
                    continue
            self.recent.append(row)
            self.behaviour.append(str(row.get("query") or ""))
        clicks = container.tracker.recent_clicks(owner, since) if container.tracker.enabled else []
        jobs = [i for i in clicks if i.startswith("job:")][:5]
        if jobs:
            self.behaviour += [str(d.get("title") or "") for d in repository.fetch_by_ids(jobs)]


def _leads(index: suggest._Index, topic: str, city: str | None) -> list[dict[str, str]]:
    """Suggestions about one topic that have records right now."""
    tokens = _words(topic)
    if not tokens:
        return []
    out: list[dict[str, str]] = []
    where = _words(city) if city else []
    local = [r for r in index.job_cities if where and _words(r[1]) == where and _matches(tokens, _words(r[0]))]
    for title, name, count in local[:2]:
        out.append(_item(f"{title} jobs in {name}", f"{title} jobs in {name}", "job", _plural(count, "open job")))
    if not local:
        for entry in [e for e in index.jobs if _matches(tokens, e.words)][:1]:
            out.append(_item(f"{entry.name} jobs", f"{entry.name} jobs", "job", _plural(entry.count, "open job")))
    if out:
        name = local[0][0] if local else out[0]["text"].removesuffix(" jobs")
        text = f"Companies hiring {name}" + (f" in {local[0][1]}" if local else "")
        out.append(_item(text, text, "company"))
    for entry in [e for e in index.suppliers if _matches(tokens, e.words)][:1]:
        text = f"{entry.name} suppliers"
        out.append(_item(text, text, "supplier", _plural(entry.count, "supplier")))
    for entry in [e for e in index.roles if _matches(tokens, e.words)][:1]:
        text = f"{entry.name} professionals"
        out.append(_item(text, text, "professional", _plural(entry.count, "profile")))
    for entries, kind, meta in ((index.events, "event", "Event"), (index.articles, "article", "Article")):
        for entry in [e for e in entries if _matches(tokens, e.words)][:1]:
            out.append(_item(entry.name, entry.name, kind, meta))
    return out


def _mixed(groups: Iterable[list[dict[str, str]]]) -> list[dict[str, str]]:
    """One of each group in turn, so a single topic does not fill the list."""
    lists, out = [list(g) for g in groups if g], []
    while lists:
        out += [g.pop(0) for g in lists]
        lists = [g for g in lists if g]
    return out


def discover(
    container: Any, *, owner: str | None, user_id: str | None, place: dict[str, Any] | None, page: int = 0
) -> dict[str, Any]:
    index = suggest._index(container.repository.collection)
    preferences = container.user_data.get_preferences(owner)
    personal = bool(preferences["personalized"])
    hidden = set(preferences["dismissed"])
    removed = set(preferences["removed_interests"])
    city, country = (place or {}).get("city"), (place or {}).get("country")
    where = _words(city) if city else []
    near = [r for r in index.job_cities if where and _words(r[1]) == where]
    place_words = {w for r in index.cities for w in r.words} | set(_words(country or ""))
    sections: list[dict[str, Any]] = []
    used: set[str] = set()

    def section(key: str, label: str, items: list[dict[str, str]], size: int = PER_SECTION, **extra: Any) -> None:
        rows = []
        seen = set(used)
        for item in items:
            name = item["text"].casefold()
            if name not in hidden and name not in seen:
                seen.add(name)
                rows.append(item)
        if not rows:
            return
        # "Refresh" shows the next ones and starts over after the last.
        first = (page * size) % len(rows) if len(rows) > size else 0
        chosen = (rows[first:] + rows[:first])[:size]
        used.update(i["text"].casefold() for i in chosen)
        sections.append({"key": key, "label": label, "items": chosen, "more": len(rows) > size, **extra})

    visitor = Visitor(container, owner, user_id, preferences) if personal and owner else None
    interests: list[str] = []
    if visitor:
        groups: list[list[dict[str, str]]] = []
        if visitor.role and visitor.role.casefold() not in removed:
            groups.append(_leads(index, visitor.role, city))
        if visitor.company:
            groups += _company_leads(index, visitor.company, near, city)
        groups += [_leads(index, _topic(t, place_words), city)[:2] for t in visitor.behaviour[:6]]
        section("for_you", "Recommended for You", _mixed(groups))
        by_interest = []
        for text in visitor.interests:
            topic = _topic(text, place_words)
            if not topic or topic in removed or topic in interests:
                continue
            leads = _leads(index, topic, city)
            if leads:
                interests.append(topic)
                by_interest.append(leads)
        section("interests", "Based on Your Interests", _mixed(by_interest), topics=interests[:8])

    trending = _trending(container, index, country, near)
    if near or trending:
        local = [
            _item(f"{t} jobs in {c}", f"{t} jobs in {c}", "job", _plural(n, "open job")) for t, c, n in near[:12]
        ]
        label = f"Trending in {country}" if trending and country else f"Open now in {city}"
        section("near_you", label, _mixed([trending, local]))
    if visitor and visitor.recent:
        section("recent", "Recently Searched", [
            _item(str(r["query"]), str(r["query"]), str(r.get("module") or "all"), "") | {"id": r["id"]}
            for r in visitor.recent
        ])
    popular = [_item(f"{e.name} jobs", f"{e.name} jobs", "job", _plural(e.count, "open job")) for e in index.jobs[:12]]
    roles = [
        _item(f"{e.name} professionals", f"{e.name} professionals", "professional", _plural(e.count, "profile"))
        for e in index.roles[:8]
    ]
    suppliers = [
        _item(f"{e.name} suppliers", f"{e.name} suppliers", "supplier", _plural(e.count, "supplier"))
        for e in index.suppliers[:8]
    ]
    latest = _mixed([
        [_item(e.name, e.name, "event", "Event") for e in index.events[:6]],
        [_item(e.name, e.name, "article", "Article") for e in index.articles[:6]],
    ])
    section("explore", "Explore Hospitality", _mixed([popular, suppliers, latest, roles]), size=6)
    return {
        "sections": sections, "location": place,
        "personalization": {
            "available": bool(owner), "enabled": personal, "signed_in": bool(user_id),
            "hidden": len(hidden) + len(removed),
        },
    }


def _company_leads(index, doc: dict[str, Any], near, city: str | None) -> list[list[dict[str, str]]]:
    """An employer looks for people for the roles it has open; a supplier for
    the places that hire (they are the ones buying)."""
    own = _words(str(doc.get("title") or ""))
    groups: list[list[dict[str, str]]] = []
    ours = [r for r in index.company_jobs if own and _words(r[0]) == own]
    if ours:
        text = f"{ours[0][0]} jobs in {ours[0][1]}"
        groups.append([_item(text, text, "job", _plural(ours[0][2], "open job"))])
    if (doc.get("company") or {}).get("is_supplier"):
        text = f"Hotels in {city}" if city else "Hotels"
        groups.append([_item(text, text, "company")])
    elif city:
        titles = {r[0].casefold() for r in near}
        roles = [e for e in index.roles if e.name.casefold() in titles][:4]
        groups.append([
            _item(f"{e.name} professionals in {city}", f"{e.name} professionals in {city}", "professional")
            for e in roles
        ])
    return groups


def _trending(container: Any, index, country: str | None, near) -> list[dict[str, str]]:
    """What several visitors from here searched. The wording shown is always
    a stored job title or role, never something a visitor typed."""
    try:
        topics = container.tracker.popular_topics(country) if container.tracker.enabled else []
    except Exception:
        return []
    names = {" ".join(e.words): e for e in index.jobs}
    roles = {" ".join(e.words): e for e in index.roles}
    out = []
    for topic, module in topics:
        key = " ".join(_words(topic))
        entry = (roles if module == "professional" else names).get(key)
        if not entry:
            continue
        text = f"{entry.name} {'professionals' if module == 'professional' else 'jobs'}"
        meta = _plural(entry.count, "profile" if module == "professional" else "open job")
        out.append(_item(text, text, "professional" if module == "professional" else "job", meta))
    return out[:6]
