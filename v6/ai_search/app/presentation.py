"""What the interface shows around a result list.

Everything here is derived from the search state and real records: applied
filters, the filter choices of a module, location scope choices, follow-up
actions and data sources. Nothing calls the LLM.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any

from . import answers, filters as filter_rules, location as places, parallel, schema_map
from .dialogue import FILTER_LABELS, entity_label
from .security import clean_untrusted_text

MODULE_LABELS = {
    "all": "All",
    "job": "Jobs",
    "company": "Companies",
    "product": "Products",
    "article": "Articles",
    "event": "Events",
    "professional": "Professionals",
    "award": "Awards",
    "faq": "FAQs",
}

# The conversation action, in the vocabulary clients use for display.
INTENTS = {
    "more": "SHOW_MORE",
    "compare": "COMPARE",
    "clarify": "CLARIFICATION",
    "language": "CLARIFICATION",
    "smalltalk": "CHAT",
    "reset": "CHAT",
    "faq": "FAQ",
    "facet": "FAQ",
    "detail": "FOLLOW_UP",
    "related_entity": "FOLLOW_UP",
    "insight": "FAQ",
    "my_jobs": "RECOMMEND",
    "similar": "RECOMMEND",
    "prep": "RECOMMEND",
    "job_alert": "NAVIGATION",
}


def turn_intent(action: str, transition: str | None, has_links: bool = False) -> str:
    if action == "faq" and has_links:
        return "NAVIGATION"
    if action == "search":
        return {
            "modification": "FILTER",
            "entity_switch": "FILTER",
            "clarification_answer": "FOLLOW_UP",
            "continuation": "FOLLOW_UP",
        }.get(transition or "", "SEARCH")
    return INTENTS.get(action, "CHAT")


def _money(value: Any) -> str:
    return f"{float(value):,.0f}"


def experience_label(filters: dict[str, Any]) -> str | None:
    low, high = filters.get("experience"), filters.get("experience_max")
    if low is None and high is None:
        return None
    if high is None:
        return f"{low:g}+ years"
    if not low:
        return "Fresher" if high <= 1 else f"Up to {high:g} years"
    return f"{low:g}–{high:g} years"


def salary_label(filters: dict[str, Any]) -> str | None:
    low, high = filters.get("salary_min"), filters.get("salary_max")
    if low is None and high is None:
        return None
    currency = f"{filters['salary_currency']} " if filters.get("salary_currency") else ""
    if high is None:
        return f"{currency}{_money(low)}+"
    if not low:
        return f"Under {currency}{_money(high)}"
    return f"{currency}{_money(low)}–{_money(high)}"


def applied_filters(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Filters of the current search as removable chips."""
    filters = state.get("filters") or {}
    chips: list[dict[str, Any]] = []
    location = state.get("location") or {}
    place = location.get("city") or location.get("country") or location.get("raw")
    if place:
        chips.append({"key": "location", "label": "Location", "value": place})
    label = experience_label(filters)
    if label:
        chips.append({"key": "experience", "label": "Experience", "value": label})
    label = salary_label(filters)
    if label:
        chips.append({"key": "salary", "label": "Salary", "value": label})
    label = filter_rules.date_label(filters)
    if label:
        chips.append({"key": "date", "label": "Date", "value": label})
    strict = set(state.get("strict_filters") or [])
    ranges = {key for group in filter_rules.RANGES for key in group}
    for key, value in filters.items():
        if key in ranges:
            continue
        if key == "posted_days":
            chips.append({"key": key, "label": "Posted", "value": filter_rules.posted_label(value)})
            continue
        if key in {"level", "department", "industry"} and key not in strict:
            # Read from the search words themselves ("executive chef").
            continue
        name = FILTER_LABELS.get(key, key.replace("_", " "))
        name = name[:1].upper() + name[1:]
        if value is True:
            chips.append({"key": key, "label": name, "value": name})
            continue
        chosen = filter_rules.values_of(value)
        for one in chosen:
            shown = str(one)
            if key in {"level", "mentions", "skill"}:
                shown = shown[:1].upper() + shown[1:]
            chip = {"key": key, "label": name, "value": shown}
            if len(chosen) > 1:
                # Removing one of several values keeps the others.
                chip["rest"] = {key: [other for other in chosen if other != one]}
            chips.append(chip)
    return chips


# ---------------------------------------------------------------------------
# Filter choices
# ---------------------------------------------------------------------------

EXPERIENCE_CHOICES = [
    ("Fresher", {"experience": 0, "experience_max": 1}),
    ("1–3 years", {"experience": 1, "experience_max": 3}),
    ("3–5 years", {"experience": 3, "experience_max": 5}),
    ("5–10 years", {"experience": 5, "experience_max": 10}),
    ("10+ years", {"experience": 10}),
]
SALARY_CHOICES = [
    ("Under AED 3,000", {"salary_max": 3000, "salary_currency": "AED"}),
    ("AED 3,000–5,000", {"salary_min": 3000, "salary_max": 5000, "salary_currency": "AED"}),
    ("AED 5,000–10,000", {"salary_min": 5000, "salary_max": 10000, "salary_currency": "AED"}),
    ("AED 10,000+", {"salary_min": 10000, "salary_currency": "AED"}),
]
LEVEL_CHOICES = [
    ("Entry level", "junior"), ("Mid level", "mid"), ("Senior", "senior"),
    ("Management", "manager"), ("Executive", "executive"), ("Internship", "intern"),
]
POSTED_CHOICES = [(filter_rules.posted_label(days), {"posted_days": days}) for days in (1, 7, 30)]
# Choices whose values come from the stored records:
# (filter, label, path, control, how many). "chips" are few and all visible,
# "checks" can be combined, "select" lists are long and searchable.
STORED_CHOICES = {
    "job": [
        ("job_type", "Job type", "job.job_type.name", "chips", 8),
        ("employment_type", "Contract type", "job.employment_type.name", "chips", 8),
        ("department", "Department", "job.departments.name", "checks", 16),
        ("industry", "Industry", "job.industries.name", "checks", 16),
        ("company", "Company", "company.name", "select", 60),
    ],
    "professional": [
        ("skill", "Skills", "professional.skills.name", "checks", 24),
        ("department", "Department", "professional.department.name", "checks", 16),
        ("industry", "Industry", "professional.industries.name", "checks", 16),
        ("company", "Current employer", "professional.current_company.name", "select", 60),
    ],
    "company": [
        ("industry", "Category", "company.industries.name", "checks", 20),
        ("company_size", "Company size", "metadata.no_of_employees", "chips", 10),
        ("supplier_category", "Supplier category", "company.supplier_categories.name", "checks", 24),
    ],
    "product": [
        ("category", "Category", "categories.name", "checks", 24),
        ("product_type", "Product type", "product_type", "chips", 8),
        ("condition", "Condition", "condition", "chips", 6),
        ("company", "Seller", "seller.company_name", "select", 60),
    ],
    "article": [("category", "Category", "category.name", "checks", 20)],
    "event": [
        ("event_type", "Event type", "event_type", "chips", 8),
        ("company", "Organiser", "company.name", "select", 60),
    ],
}
MAX_PLACES = 40
_choices_cache: dict[tuple[int, str], tuple[float, list[dict[str, Any]]]] = {}
CHOICES_TTL_SECONDS = 15 * 60


def clear_cache() -> None:
    _choices_cache.clear()


def _place_choices(repository: Any, module: str) -> list[dict[str, Any]]:
    """Cities (else countries) that records of this module really have."""
    out: dict[str, dict[str, Any]] = {}
    cities = schema_map.location_paths(module, "city")
    if cities:
        for value in repository.common_values(module, cities[0], limit=MAX_PLACES):
            city = places.clean_city(value)
            if city and city.casefold() not in out:
                country = places.CITY_COUNTRY.get(city)
                out[city.casefold()] = {"label": city, "location": {"city": city, "country": country}}
    path = next((p for p in schema_map.location_paths(module, "country") if p.endswith(".name")), None)
    if path:
        for value in repository.common_values(module, path, limit=20):
            country = places.clean_country(value)
            if country and country.casefold() not in out:
                out[country.casefold()] = {"label": country, "location": {"city": None, "country": country}}
    return list(out.values())


def _stored_choices(repository: Any, module: str) -> list[dict[str, Any]]:
    key = (id(repository.collection), module)
    cached = _choices_cache.get(key)
    if cached and time.monotonic() - cached[0] < CHOICES_TTL_SECONDS:
        return cached[1]

    def names(path: str, limit: int) -> list[str]:
        try:
            return repository.common_values(module, path, limit=limit)
        except Exception:
            return []

    def locations() -> list[dict[str, Any]]:
        try:
            return _place_choices(repository, module)
        except Exception:
            return []

    wanted = STORED_CHOICES.get(module, [])
    found = parallel.modules([locations, *(partial(names, c[2], c[4]) for c in wanted)])
    groups: list[dict[str, Any]] = []
    if len(found[0]) > 1:
        groups.append({"key": "location", "label": "Location", "control": "select", "options": found[0]})
    for (filter_key, label, _, control, _), rows in zip(wanted, found[1:]):
        options = [
            {"label": clean_untrusted_text(name, 60) or name, "filters": {filter_key: name}}
            for name in rows
        ]
        # One value describes every record: choosing it changes nothing.
        if len(options) > 1 or (options and control == "chips"):
            groups.append(
                {"key": filter_key, "label": label, "control": control, "options": options,
                 **({"multiple": True} if control == "checks" else {})}
            )
    _choices_cache[key] = (time.monotonic(), groups)
    return groups


def filter_options(repository: Any, state: dict[str, Any]) -> list[dict[str, Any]]:
    """Filters the current module really has, each with its control.

    control: chips | checks (several values) | select (long, searchable list)
             | range (slider with presets) | dates | toggles
    """
    module = state.get("entity")
    if not module:
        return []

    def choices(pairs: Any) -> list[dict[str, Any]]:
        return [{"label": label, "filters": value} for label, value in pairs]

    stored = {g["key"]: dict(g) for g in _stored_choices(repository, module)}
    groups: list[dict[str, Any]] = []
    if "location" in stored:
        groups.append(stored.pop("location"))
    if schema_map.filter_applies(module, "experience"):
        groups.append(
            {
                "key": "experience", "label": "Experience", "control": "range",
                "range": {"from": "experience", "to": "experience_max", "min": 0, "max": 30,
                          "step": 1, "unit": "years"},
                "options": choices(EXPERIENCE_CHOICES),
            }
        )
    if schema_map.filter_applies(module, "date_from"):
        groups.append(
            {"key": "date", "label": "Dates", "control": "dates",
             "options": choices(filter_rules.event_date_choices())}
        )
    if module == "company":
        groups.append(
            {"key": "is_supplier", "label": "Suppliers", "control": "toggles",
             "options": [{"label": "Hospitality suppliers", "filters": {"is_supplier": True}}]}
        )
        if not (state.get("filters") or {}).get("is_supplier"):
            stored.pop("supplier_category", None)
    first = [k for k in ("job_type", "skill", "category", "industry", "event_type") if k in stored]
    groups += [stored.pop(k) for k in first]
    if schema_map.filter_applies(module, "salary_min"):
        currency = (state.get("filters") or {}).get("salary_currency") or "AED"
        groups.append(
            {
                "key": "salary", "label": "Salary", "control": "range",
                "range": {"from": "salary_min", "to": "salary_max", "min": 0, "max": 50000,
                          "step": 500, "unit": currency},
                "options": choices(SALARY_CHOICES),
                "note": "Only listings that state an amount can match.",
            }
        )
    if schema_map.filter_applies(module, "posted_days"):
        groups.append(
            {"key": "posted_days", "label": "Date posted", "control": "chips",
             "options": choices(POSTED_CHOICES)}
        )
    if schema_map.filter_applies(module, "level"):
        groups.append(
            {"key": "level", "label": "Seniority", "control": "chips",
             "options": [{"label": a, "filters": {"level": b}} for a, b in LEVEL_CHOICES]}
        )
    groups += stored.values()
    more = []
    if schema_map.filter_applies(module, "verified"):
        more.append({"label": "Verified", "filters": {"verified": True}})
    if schema_map.filter_applies(module, "currently_working"):
        more.append({"label": "Currently employed", "filters": {"currently_working": True}})
    if schema_map.filter_applies(module, "featured"):
        more.append({"label": "Featured", "filters": {"featured": True}})
    if more:
        groups.append({"key": "more", "label": "More", "control": "toggles", "options": more})
    return groups


def quick_filters(state: dict[str, Any], results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Refinements that some, but not all, of the shown records satisfy.

    A choice every record already meets changes nothing, and one that none of
    them meets would probably empty the list, so neither is offered.
    """
    module = state.get("entity")
    filters = state.get("filters") or {}
    if not module or len(results) < 3:
        return []
    out: list[dict[str, Any]] = []

    def offer(label: str, change: dict[str, Any], test: Any) -> None:
        keys = {g for k in change for group in filter_rules.RANGES if k in group for g in group} | set(change)
        if keys & set(filters):
            return
        hits = sum(1 for r in results if test(r, r.get("metadata") or {}))
        if 0 < hits < len(results):
            out.append({"label": label, "filters": change})

    def common(key: str, label: str = "{}") -> None:
        if filters.get(key):
            return
        counted: dict[str, int] = {}
        for r in results:
            value = (r.get("metadata") or {}).get(QUICK_FIELDS[(module, key)])
            for one in filter_rules.values_of(value)[:4]:
                counted[str(one)] = counted.get(str(one), 0) + 1
        ranked = sorted(counted.items(), key=lambda item: (-item[1], item[0]))
        for name, hits in ranked:
            if 1 < hits < len(results):
                out.append({"label": label.format(clean_untrusted_text(name, 40)), "filters": {key: name}})
                return

    def luxury(r: dict[str, Any], _: Any) -> bool:
        text = " ".join(str(r.get(k) or "") for k in ("title", "company", "description", "snippet"))
        return "luxury" in text.casefold() and "hotel" in text.casefold()

    if module == "professional":
        offer("10+ years", {"experience": 10}, lambda r, m: float(m.get("experience_years") or 0) >= 10)
        offer("Currently employed", {"currently_working": True}, lambda r, m: m.get("currently_working"))
        offer("Verified", {"verified": True}, lambda r, m: m.get("verified"))
        offer("Luxury hotel experience", {"mentions": "luxury hotel"}, luxury)
        common("skill", "{} skills")
    elif module == "job":
        recent = (datetime.now(timezone.utc) - timedelta(days=7)).date().isoformat()
        offer("Posted this week", {"posted_days": 7}, lambda r, m: str(m.get("posted") or "") >= recent)
        common("job_type")
        offer("Luxury hotels", {"mentions": "luxury hotel"}, luxury)
        common("department")
    elif module == "company":
        offer("Verified", {"verified": True}, lambda r, m: m.get("verified"))
        offer("Suppliers", {"is_supplier": True}, lambda r, m: m.get("is_supplier"))
        common("industry")
        common("company_size", "{} employees")
    elif module == "product":
        common("category")
    elif module == "article":
        common("category")
    elif module == "event":
        month = filter_rules.event_date_choices()[2][1]
        offer("Next 3 months", month,
              lambda r, m: month["date_from"] <= str(m.get("starts") or "")[:10] <= month["date_to"])
        common("event_type", "{} events")
    return out[:5]


# Where a result card keeps the value of a filter.
QUICK_FIELDS = {
    ("professional", "skill"): "skills", ("job", "job_type"): "job_type",
    ("job", "department"): "departments", ("company", "industry"): "industries",
    ("company", "company_size"): "company_size", ("product", "category"): "categories",
    ("article", "category"): "category", ("event", "event_type"): "event_type",
}


def sort_options(state: dict[str, Any]) -> list[dict[str, str]]:
    options = [
        {"value": "relevance", "label": "Most relevant"},
        {"value": "newest", "label": "Upcoming first" if state.get("entity") == "event" else "Newest first"},
    ]
    if state.get("entity") == "job":
        options.append({"value": "salary_high", "label": "Highest stated salary"})
    return options


# ---------------------------------------------------------------------------
# Location scope and next steps
# ---------------------------------------------------------------------------


def scope_actions(state: dict[str, Any], counts: dict[str, int] | None) -> list[dict[str, Any]]:
    """"Dubai only" / "Entire UAE" / "Worldwide" for the current search."""
    entity = state.get("entity")
    everywhere = state.get("module") == "all"
    if not everywhere and (not entity or not schema_map.location_paths(entity, "country")):
        return []
    has_city = everywhere or bool(schema_map.location_paths(entity, "city"))
    location = state.get("location") or {}
    near = state.get("near") or {}
    city = location.get("city") or near.get("city")
    country = location.get("country") or near.get("country")
    counts = counts or {}
    actions = []

    def add(label: str, scope: str, count: int | None) -> None:
        actions.append(
            {
                "label": label,
                "operation": "set_scope",
                "scope": scope,
                "location": {"city": city if scope == "city" else None,
                             "country": country if scope != "worldwide" else None},
                **({"count": count} if count is not None else {}),
            }
        )

    if has_city and city and not location.get("city") and counts.get("city", 1):
        add(f"{city} only", "city", counts.get("city"))
    adds_records = counts.get("country", 1) > counts.get("city", 0)
    if country and adds_records and (location.get("city") or not location.get("country")):
        add(f"Entire {short_country(country)}", "country", counts.get("country"))
    if location.get("city") or location.get("country") or location.get("raw"):
        add("Worldwide", "worldwide", None)
    elif (
        near
        and not state.get("location_any")
        and counts.get("total", 1) > max(counts.get("country", 0), counts.get("city", 0))
    ):
        add("Worldwide", "worldwide", counts.get("total"))
    return actions


def short_country(name: str) -> str:
    return {"United Arab Emirates": "UAE", "United Kingdom": "UK", "United States": "USA"}.get(name, name)


def the_country(name: str) -> str:
    return f"the {short_country(name)}" if name.startswith("United ") else name


def near_answer(state: dict[str, Any], counts: dict[str, int], sort: str | None) -> str | None:
    """"I found 12 ... in Dubai. 38 more across the UAE ...": real counts only."""
    near = state.get("near") or {}
    total = int(counts.get("total") or 0)
    if not total:
        return None
    city, country = near.get("city"), near.get("country")
    in_city = int(counts.get("city") or 0) if city else 0
    in_country = int(counts.get("country") or 0) if country else 0
    # A city can hold records stored without a country.
    in_country = max(in_country, in_city)
    elsewhere = max(total - in_country, 0)

    def what(count: int) -> str:
        return answers.describe_search({**state, "location": {}}, count)

    if in_city:
        text = f"I found {in_city:,} {what(in_city)} in {city}."
        rest = in_country - in_city
        if rest and country:
            text += f" I also found {rest:,} more across {the_country(country)}"
            text += f" and {elsewhere:,} in other countries." if elsewhere else "."
        elif elsewhere:
            text += f" I also found {elsewhere:,} in other places."
    elif in_country and country:
        where = the_country(country)
        text = f"I found {in_country:,} {what(in_country)} in {where}"
        text += f", none of them in {city}." if city else "."
        if elsewhere:
            text += f" I also found {elsewhere:,} in other countries."
    else:
        place = city or (the_country(country) if country else None)
        text = f"I found {total:,} {what(total)}"
        text += f", none of them in {place}." if place else "."
        return text
    if (in_country > in_city or elsewhere) and sort not in {"newest", "salary_high"}:
        text += " Equally relevant results near you come first."
    return text


def empty_actions(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Ways out of an empty result list, each one a real operation."""
    actions = scope_actions(state, None)
    if applied_filters({**state, "location": {}}):
        actions.append({"label": "Remove filters", "operation": "clear_filters"})
    if state.get("module") != "all" and state.get("entity"):
        actions.append({"label": "Search all modules", "operation": "set_module", "module": "all"})
    return actions


def suggested_questions(state: dict[str, Any], results: list[dict[str, Any]]) -> list[str]:
    """Follow-ups phrased the way the dialogue layer understands them."""
    entity = state.get("entity")
    words = answers.show_words(state.get("keywords") or [])
    location = state.get("location") or {}
    place = location.get("city") or location.get("country")
    where = f" in {place}" if place else ""
    out: list[str] = []
    if not results:
        return out
    if len(results) >= 3:
        out.append("Compare the first three")
    elif len(results) == 2:
        out.append("Compare the first two")
    if entity == "professional":
        if words:
            out += [f"Companies hiring {words}{where}", f"{words} jobs{where}"]
    elif entity == "job":
        if words:
            out += [f"Companies hiring {words}{where}", f"{words} professionals{where}"]
        out.append("How do I prepare for the first one?")
    elif entity in {"company", "product", "article"}:
        first = clean_untrusted_text(results[0].get("title"), 60)
        if entity == "company" and first:
            several = len(results) > 1
            out.append("Jobs at these companies" if several else f"Jobs at {first}")
            out.append("HR managers at these companies" if several else f"HR managers at {first}")
        if entity == "article":
            if state.get("sort") != "newest":
                out.append("Show newest articles")
        out.append("Show similar ones to the first one")
    elif entity == "event":
        out.append("Show similar ones to the first one")
    return list(dict.fromkeys(q[:1].upper() + q[1:] for q in out))[:4]


def understood(state: dict[str, Any]) -> str:
    """Plain-language account of the search that ran."""
    if state.get("module") == "all":
        filters = state.get("filters") or {}
        topics = [str(filters[k]) for k in ("level", "department", "industry") if filters.get(k)]
        words = answers.show_words([*topics, *(state.get("keywords") or [])])
        place = answers.location_text(state)
        return f"“{words}” in all modules" + (f", in {place}" if place else "")
    text = answers.describe_search(state, 2)
    return text[:1].upper() + text[1:]


def sources(
    results: list[dict[str, Any]], totals: dict[str, int], newest: dict[str, str | None]
) -> list[dict[str, Any]]:
    """Where the shown records come from."""
    out: list[dict[str, Any]] = []
    for module in dict.fromkeys(str(r.get("entity_type")) for r in results):
        out.append(
            {
                "module": module,
                "label": f"Hozpitality {MODULE_LABELS.get(module, entity_label(module))}",
                "count": totals.get(module),
                "latest_record": newest.get(module),
            }
        )
    return out
