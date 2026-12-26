"""The visitor's own place, used only to order equally relevant results.

Members: city and country of their Hozpitality profile. Guests: the country
the site already detected or the visitor picked in the header. An explicit
place in the request always wins, and "worldwide" switches this off.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

from .config import settings
from .evidence import location_parts
from .normalization import normalize
from .query_understanding import CITIES, CITY_COUNTRY, COUNTRIES

_PLACE_RE = re.compile(r"^[^\W\d_][\w .,'()&-]{1,79}$", re.UNICODE)
_TTL_SECONDS = 300.0
_cache: dict[tuple[int, str], tuple[float, dict[str, Any] | None]] = {}
_lock = threading.Lock()


def clear_cache() -> None:
    _cache.clear()


def clean_city(value: Any) -> str | None:
    """"Dubai - United Arab Emirates" / "Abu Dhabi , Dubai" -> one city name."""
    if not isinstance(value, str) or not _PLACE_RE.match(value.strip()):
        return None
    for part in re.split(r"\s+-\s+|\s*,\s*", value.strip()):
        if normalize(part) in CITIES:
            return CITIES[normalize(part)]
    first = re.split(r"\s+-\s+|\s*,\s*", value.strip())[0].strip()
    return first if 2 <= len(first) <= 60 and normalize(first) not in COUNTRIES else None


def clean_country(value: Any) -> str | None:
    if not isinstance(value, str) or not _PLACE_RE.match(value.strip()):
        return None
    return COUNTRIES.get(normalize(value), value.strip())


def profile_location(repository: Any, user_id: str | None) -> dict[str, Any] | None:
    if not user_id:
        return None
    key = (id(repository.collection), user_id)
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < _TTL_SECONDS:
        return cached[1]
    found = None
    try:
        docs = repository.fetch_by_ids([f"professional:{user_id}", f"company:{user_id}"])
    except Exception:
        return None
    for doc in docs:
        parts = location_parts(doc)
        city = clean_city(parts.get("city"))
        country = clean_country(parts.get("country")) or (CITY_COUNTRY.get(city) if city else None)
        if city or country:
            found = {"city": city, "country": country, "source": "profile"}
            break
    with _lock:
        if len(_cache) > 5000:
            _cache.clear()
        _cache[key] = (time.monotonic(), found)
    return found


def visitor_place(
    repository: Any, user_id: str | None, context: dict[str, Any] | None
) -> dict[str, Any] | None:
    """{"city", "country", "source"} or None when nothing is known."""
    context = context or {}
    if not settings.location_preference_enabled or context.get("prefer_nearby") is False:
        return None
    profile = profile_location(repository, user_id)
    if profile:
        return profile
    city, country = clean_city(context.get("city")), clean_country(context.get("country"))
    if city and not country:
        country = CITY_COUNTRY.get(city)
    if not city and not country:
        return None
    return {"city": city, "country": country, "source": "detected"}
