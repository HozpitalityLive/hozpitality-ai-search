"""Filter vocabulary shared by the text and the interface.

One filter state exists per search (state["filters"]). A sentence ("posted this
week", "with HACCP skills") and a click both end up as the same keys and the
same values, and everything here is deterministic.

New keys on top of the Phase 1 ones:

  posted_days            jobs, products, articles added in the last N days
  date_from / date_to    first / last day (ISO) an event may start on
  skill, company, company_size, product_type, condition
  mentions               words the record's own text must contain, for facts
                         that have no field ("luxury hotel", "5-star hotel")

Name filters accept one value or a list; a list means "any of these".
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .normalization import normalize, tokens
from .query_understanding import CITIES, CITY_COUNTRY, COUNTRIES

RANGES = (
    ("experience", "experience_max"),
    ("salary_min", "salary_max", "salary_currency"),
    ("date_from", "date_to"),
)
# Names a client may use to remove a whole range.
RANGE_NAMES = {
    "experience": RANGES[0],
    "salary": RANGES[1], "salary_min": RANGES[1], "salary_max": RANGES[1],
    "date": RANGES[2], "date_from": RANGES[2], "date_to": RANGES[2],
}


def values_of(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def text_of(value: Any, joiner: str = " or ") -> str:
    return joiner.join(str(v) for v in values_of(value))


# ---------------------------------------------------------------------------
# Words in a record's own text
# ---------------------------------------------------------------------------

_STAR_RE = re.compile(r"^(\d|one|two|three|four|five|six|seven)[\s-]*stars?$")
_NUMBER_WORDS = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven"}


def mention_patterns(value: Any) -> list[str]:
    """One regex per word that must appear. "5-star" also finds "five star"."""
    out: list[str] = []
    for phrase in values_of(value):
        text = re.sub(r"\b(\d|one|two|three|four|five|six|seven)\s+stars?\b", r"\1-star", normalize(str(phrase)))
        for word in tokens(text):
            star = _STAR_RE.match(word)
            if star:
                digit = next((d for d, w in _NUMBER_WORDS.items() if star.group(1) in {d, w}), star.group(1))
                pattern = rf"(?:{digit}|{_NUMBER_WORDS.get(digit, digit)})[\s-]*stars?"
            else:
                stem = word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
                pattern = re.escape(stem)
            if pattern not in out:
                out.append(pattern)
    return out[:8]


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

_MONTHS = {
    name: number
    for number, names in enumerate(
        (("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
         ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sept", "sep"),
         ("october", "oct"), ("november", "nov"), ("december", "dec")), 1)
    for name in names
}
_MONTH_RE = re.compile(
    rf"\b(?:in|during|this|for)\s+({'|'.join(sorted(_MONTHS, key=len, reverse=True))})\b(?:\s+(20\d\d))?"
)
_SPAN_RE = re.compile(
    r"\b(?:in|within|over|during)?\s*(?:the\s+)?(?P<way>next|coming|last|past)\s+(?:(?P<n>\d{1,3})\s+)?(?P<unit>day|week|month)s?\b"
)
_POSTED_LEAD = r"(?:(?:that\s+(?:were|are)\s+|which\s+were\s+)?(?:newly\s+)?(?:posted|added|published|listed)\s+(?:in\s+|within\s+|over\s+)?)?"
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30}


def _month(day: date, offset: int) -> tuple[date, date]:
    index = day.year * 12 + day.month - 1 + offset
    first = date(index // 12, index % 12 + 1, 1)
    index += 1
    return first, date(index // 12, index % 12 + 1, 1) - timedelta(days=1)


def _event_dates(low: str, today: date) -> tuple[date | None, date | None, tuple[int, int]] | None:
    week = today - timedelta(days=today.weekday())
    fixed = (
        (r"\btoday\b", today, today),
        (r"\btomorrow\b", today + timedelta(days=1), today + timedelta(days=1)),
        (r"\bthis\s+weekend\b", max(today, week + timedelta(days=5)), week + timedelta(days=6)),
        (r"\bthis\s+week\b", today, week + timedelta(days=6)),
        (r"\bnext\s+week\b", week + timedelta(days=7), week + timedelta(days=13)),
        (r"\bthis\s+month\b", *_month(today, 0)),
        (r"\bnext\s+month\b", *_month(today, 1)),
        (r"\bthis\s+year\b", date(today.year, 1, 1), date(today.year, 12, 31)),
        (r"\bnext\s+year\b", date(today.year + 1, 1, 1), date(today.year + 1, 12, 31)),
        (r"\bupcoming\b", today, None),
    )
    for pattern, start, end in fixed:
        match = re.search(pattern, low)
        if match:
            return start, end, match.span()
    match = _SPAN_RE.search(low)
    if match and match.group("way") in {"next", "coming"}:
        days = int(match.group("n") or 1) * _UNIT_DAYS[match.group("unit")]
        return today, today + timedelta(days=min(days, 730)), match.span()
    match = _MONTH_RE.search(low)
    if match:
        month = _MONTHS[match.group(1)]
        year = int(match.group(2) or (today.year + (1 if month < today.month else 0)))
        start, end = _month(date(year, month, 1), 0)
        return start, end, match.span()
    return None


def take_dates(low: str, entity: str | None) -> tuple[dict[str, Any], str]:
    """Date filters stated in the text, and the text without them."""
    today = datetime.now(timezone.utc).date()
    if entity == "event":
        found = _event_dates(low, today)
        if not found:
            return {}, low
        start, end, span = found
        out = {k: v.isoformat() for k, v in (("date_from", start), ("date_to", end)) if v}
        return out, " ".join((low[: span[0]] + " " + low[span[1] :]).split())
    if entity not in {"job", "product", "article"}:
        return {}, low
    for pattern, days in (
        (rf"{_POSTED_LEAD}\btoday\b", 1),
        (rf"{_POSTED_LEAD}\bthis\s+week\b", 7),
        (rf"{_POSTED_LEAD}\bthis\s+month\b", 30),
    ):
        match = re.search(pattern, low)
        if match:
            return {"posted_days": days}, " ".join((low[: match.start()] + " " + low[match.end() :]).split())
    match = re.search(_POSTED_LEAD + _SPAN_RE.pattern, low)
    if match and match.group("way") in {"last", "past"}:
        days = min(int(match.group("n") or 1) * _UNIT_DAYS[match.group("unit")], 365)
        return {"posted_days": max(days, 1)}, " ".join((low[: match.start()] + " " + low[match.end() :]).split())
    return {}, low


_STARS_RE = re.compile(r"\b(\d|one|two|three|four|five|six|seven)[\s-]*stars?\b")


def take_stars(low: str) -> tuple[str | None, str]:
    """"5-star": there is no rating field, so the record must say it."""
    match = _STARS_RE.search(low.casefold())
    if not match:
        return None, low
    digit = next((d for d, w in _NUMBER_WORDS.items() if match.group(1) in {d, w}), match.group(1))
    return f"{digit}-star", " ".join((low[: match.start()] + " " + low[match.end() :]).split())


_SKILL_RES = (
    re.compile(r"\b(?:who\s+(?:are|is)\s+)?skilled\s+(?:in|at|with)\s+(?P<s>[a-z0-9&+#./ -]{2,40})$"),
    re.compile(r"\b(?:with|having|who\s+have)\s+(?:the\s+)?(?P<s>[a-z0-9&+#./-]+(?:\s+[a-z0-9&+#./-]+){0,2})\s+skills?\b"),
    re.compile(r"\bwith\s+skills?\s+(?:in|of|like)\s+(?P<s>[a-z0-9&+#./ -]{2,40})$"),
)


def take_skill(low: str, entity: str | None) -> tuple[str | None, str]:
    if entity != "professional":
        return None, low
    for pattern in _SKILL_RES:
        match = pattern.search(low)
        if match and match.group("s").strip() not in {"good", "strong", "the right", "excellent"}:
            rest = " ".join((low[: match.start()] + " " + low[match.end() :]).split())
            return match.group("s").strip(), rest
    return None, low


# ---------------------------------------------------------------------------
# Contradictions
# ---------------------------------------------------------------------------

_YEARS = r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)"
_AT_LEAST = r"(?:more\s+than|over|at\s+least|minimum(?:\s+of)?|min\.?|above)"
_AT_MOST = r"(?:less\s+than|under|below|up\s+to|maximum(?:\s+of)?|max\.?|at\s+most)"
_AMOUNT = r"(?:[a-z]{3}\s+)?(\d{1,3}(?:,\d{3})+|\d{4,7})"


def _bounds(low: str, amount: str) -> tuple[float | None, float | None]:
    def number(lead: str) -> float | None:
        match = re.search(rf"\b{lead}\s+{amount}", low)
        return float(match.group(1).replace(",", "")) if match else None

    return number(_AT_LEAST), number(_AT_MOST)


def stated_bounds(low: str) -> dict[str, Any]:
    """Both ends of "more than 5 but less than 10 years", when both are said."""
    low = re.sub(rf"\b{_AT_LEAST}\s+(\d{{1,2}})\s+(?:and|but)\s+(?={_AT_MOST})", lambda m: m.group(0).replace(m.group(1), f"{m.group(1)} years", 1), low)
    out: dict[str, Any] = {}
    least, most = _bounds(low, _YEARS)
    if least is not None and most is not None:
        out.update(experience=int(least), experience_max=int(most))
    least, most = _bounds(low, _AMOUNT)
    if least is not None and most is not None:
        out.update(salary_min=least, salary_max=most)
    return out


def places_named(text: str) -> list[str]:
    """Distinct known cities in a sentence, longest names first ("New Delhi")."""
    low = text.casefold()
    found: list[tuple[int, str]] = []
    for alias, name in sorted(CITIES.items(), key=lambda item: -len(item[0])):
        for match in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", low):
            low = low[: match.start()] + " " * len(alias) + low[match.end() :]
            if name not in [n for _, n in found]:
                found.append((match.start(), name))
    return [name for _, name in sorted(found)]


def conflict(low: str, filters: dict[str, Any]) -> dict[str, Any] | None:
    """A contradiction to ask about, with the ways out. None when consistent."""
    found = range_conflict(filters)
    if found:
        return found
    if re.search(r"\binstead\s+of\b|\brather\s+than\b|\bnot\s+(?:in\s+)?[a-z]", low):
        return None
    cities = places_named(low)
    if len(cities) > 1:
        listed = ", ".join(cities[:-1]) + f" or {cities[-1]}"
        return {
            "keys": ["location"], "options": cities[:4],
            "question": f"I can search one city at a time. Which should I use: {listed}?",
        }
    if cities:
        home = CITY_COUNTRY.get(cities[0])
        for alias, country in COUNTRIES.items():
            # "us" is also a pronoun; "Dubai" is listed as a country alias.
            if alias in {"us", "dubai"} or country == home or not home or normalize(cities[0]) == normalize(country):
                continue
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", low):
                return {
                    "keys": ["location"], "options": [cities[0], country],
                    "question": f"{cities[0]} is in {_the(home)}, not {_the(country)}. Which one should I search?",
                }
    return None


def _the(country: str) -> str:
    return f"the {country}" if country.startswith("United ") else country


def range_conflict(filters: dict[str, Any]) -> dict[str, Any] | None:
    low, high = filters.get("experience"), filters.get("experience_max")
    if low is not None and high is not None and float(low) > float(high):
        return {
            "keys": list(RANGES[0]), "options": [f"More than {low:g} years", f"Less than {high:g} years"],
            "question": f"Nobody can have more than {low:g} and less than {high:g} years of experience. Which one did you mean?",
        }
    low, high = filters.get("salary_min"), filters.get("salary_max")
    if low is not None and high is not None and float(low) > float(high):
        money = filters.get("salary_currency") or "AED"
        return {
            "keys": list(RANGES[1]),
            "options": [f"Salary above {money} {low:,.0f}", f"Salary under {money} {high:,.0f}"],
            "question": f"A salary can't be above {low:,.0f} and below {high:,.0f} at once. Which limit should I use?",
        }
    low, high = filters.get("date_from"), filters.get("date_to")
    if low and high and str(low) > str(high):
        return {
            "keys": list(RANGES[2]), "options": ["Upcoming events", "Events this month"],
            "question": "The end date is before the start date. Which dates should I use?",
        }
    return None


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def posted_label(days: Any) -> str:
    days = int(days)
    return {1: "Past 24 hours", 7: "Past week", 30: "Past month"}.get(days, f"Past {days} days")


def _day(value: str) -> str:
    parsed = date.fromisoformat(str(value)[:10])
    return f"{parsed.day} {parsed:%b %Y}"


def date_label(filters: dict[str, Any]) -> str | None:
    start, end = filters.get("date_from"), filters.get("date_to")
    if not start and not end:
        return None
    if start and end:
        return _day(start) if start == end else f"{_day(start)} – {_day(end)}"
    return f"From {_day(start)}" if start else f"Until {_day(end)}"


def event_date_choices() -> list[tuple[str, dict[str, str]]]:
    today = datetime.now(timezone.utc).date()
    out = []
    for label, (start, end) in (
        ("This month", (today, _month(today, 0)[1])),
        ("Next month", _month(today, 1)),
        ("Next 3 months", (today, today + timedelta(days=90))),
    ):
        out.append((label, {"date_from": start.isoformat(), "date_to": end.isoformat()}))
    return out
