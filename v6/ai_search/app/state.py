"""Conversation state: shape, legacy migration, merging and result history.

State document (stored under ``state`` in ai_search_conversations):

{
  "entity": "job",
  "location": {"city": "Dubai", "country": "United Arab Emirates", "raw": null},
  "location_any": false,              # user explicitly asked for "anywhere"
  "keywords": ["chef"],
  "filters": {"level": "manager", "accommodation": true},
  "strict_filters": ["level", "accommodation"],
  "pending": null | {"field": "keywords" | "location"},
  "topic": "<signature of entity+keywords+location>",
  "shown": ["job:1", ...],            # everything displayed for this topic (<= 100)
  "current_list": ["job:1", ...],     # numbered list of the current search incl.
                                      # "show more" pages: #1..#n (<= 50)
  "last_results": ["job:6"],          # the page displayed by the latest turn (<= 5)
  "result_history": [{...}],          # bounded reference history (<= 50)
  "focus": "job:1" | null,            # last result the user referred to
  "previous_focus": "job:9" | null,
  "turn": 3,
  "sort": null | "newest" | "salary_high",
  "module": null | "all",             # "all": one search across every module
  "module_base": null | {...},        # search as it was before switching module
  "original_query": "...",            # the message that started this search
  "near": null | {"city", "country", "source"},  # ranking preference in use
  "search_id": "...",                 # identity of the current result list
  "totals": {...},                    # counts of the current result list
  "searches": [{...}]                 # recent searches, so an older result
                                      # list can still be continued
}
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from .config import settings
from . import filters as filter_rules
from .dialogue import TurnIntent
from .schema_map import filter_applies
from .query_understanding import SearchPlan

REPO_FILTER_KEYS = {
    "is_supplier",
    "industry_context",
    "supplier_category",
    "salary_min",
    "salary_max",
    "salary_currency",
    "experience_max",
    "employment_type",
    "job_type",
    "event_type",
    "verified",
    "featured",
    "currently_working",
    "accommodation",
    "skill",
    "company",
    "company_size",
    "product_type",
    "condition",
    "mentions",
    "posted_days",
    "added_since",
    "date_from",
    "date_to",
}
PLAN_FIELD_KEYS = {"level", "experience", "department", "industry", "category"}


def empty_state() -> dict[str, Any]:
    return {
        "entity": None,
        "entity_source": None,
        "related": None,
        "related_role": None,
        "last_transition": None,
        "location": {"city": None, "country": None, "raw": None},
        "location_asked": False,
        "location_any": False,
        "keywords": [],
        "filters": {},
        "strict_filters": [],
        "pending": None,
        "topic": None,
        "shown": [],
        "current_list": [],
        "last_results": [],
        "result_history": [],
        "focus": None,
        "previous_focus": None,
        "turn": 0,
        "job_draft": None,                # last chat job draft, for "make it part time"
        "sort": None,
        "module": None,
        "module_base": None,
        "original_query": None,
        "near": None,
        "search_id": None,
        "totals": None,
        "more_available": False,
        "interactive": False,             # client shows filter and scope choices
        "exclude": [],                    # records a "similar to ..." list starts from
        "searches": [],
        "comparison": None,               # {"entity", "ids", "active"}
    }


def normalize_state(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Load a stored state, migrating the Phase 3 prototype shape."""
    state = empty_state()
    if not isinstance(raw, dict):
        return state
    for key in state:
        if key in raw and raw[key] is not None:
            state[key] = copy.deepcopy(raw[key])
    location = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    state["location"] = {
        "city": location.get("city"),
        "country": location.get("country"),
        "raw": location.get("raw"),
    }
    state["filters"] = dict(raw.get("filters") or {})
    state["keywords"] = [str(k) for k in (raw.get("keywords") or [])][:12]

    # Legacy prototype stored full result dicts in last_result_items and
    # "type:id" keys in last_results. Rebuild a proper history from them.
    legacy_items = raw.get("last_result_items")
    if legacy_items and not raw.get("result_history"):
        entries = [
            history_entry(item, turn=0, position=i + 1)
            for i, item in enumerate(legacy_items)
        ]
        state["result_history"] = entries
        state["last_results"] = [entry["key"] for entry in entries]
        state["current_list"] = list(state["last_results"])
        state["shown"] = list(state["last_results"])
    if not state["topic"] and (state["entity"] or state["keywords"]):
        state["topic"] = topic_signature(state)
    return state


def public_state(state: dict[str, Any]) -> dict[str, Any]:
    location = state.get("location") or {}
    return {
        "entity": state.get("entity"),
        "location": {
            "city": location.get("city"),
            "country": location.get("country"),
            **({"raw": location["raw"]} if location.get("raw") else {}),
        },
        "keywords": list(state.get("keywords") or []),
        "filters": dict(state.get("filters") or {}),
        "strict_filters": list(state.get("strict_filters") or []),
        "last_results": list(state.get("last_results") or []),
        "current_list": list(state.get("current_list") or []),
        "pending": state.get("pending"),
        "sort": state.get("sort") or "relevance",
        "module": state.get("module") or state.get("entity"),
        "original_query": state.get("original_query"),
        "comparison": (
            {"entity": state["comparison"].get("entity"), "ids": list(state["comparison"].get("ids") or [])}
            if state.get("comparison")
            else None
        ),
    }


def topic_signature(state: dict[str, Any]) -> str:
    """Identity of the current topic; filters are refinements of a topic."""
    location = state.get("location") or {}
    payload = {
        "entity": state.get("entity"),
        "keywords": sorted(state.get("keywords") or []),
        "location": [
            location.get("city"),
            location.get("country"),
            location.get("raw"),
        ],
    }
    return hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def has_search(state: dict[str, Any]) -> bool:
    return bool(state.get("entity") or state.get("keywords"))


def saved_search(state: dict[str, Any]) -> dict[str, Any]:
    """The fields needed to run the current search again later."""
    return {
        **{key: copy.deepcopy(state.get(key)) for key in SEARCH_FIELDS},
        "search_id": state.get("search_id"),
    }


def has_location(state: dict[str, Any]) -> bool:
    location = state.get("location") or {}
    return bool(location.get("city") or location.get("country") or location.get("raw"))


# Search-state fields (a conversation can hold several independent searches;
# these belong to the CURRENT one). Result history is conversation-level.
SEARCH_FIELDS = (
    "entity",
    "entity_source",
    "keywords",
    "location",
    "location_any",
    "location_asked",
    "filters",
    "strict_filters",
    "pending",
    "related",
    "related_role",
    "sort",
    "module",
    "module_base",
    "original_query",
    "exclude",
)
# Kept for each recent search so that its result list can be continued.
SNAPSHOT_FIELDS = (
    *SEARCH_FIELDS, "topic", "shown", "near", "search_id", "totals", "more_available", "interactive",
)
MAX_SEARCHES = 5
# Keywords describing people/positions transfer between jobs and
# professionals ("chef jobs" <-> "chef professionals") but not to companies,
# products, articles, events, awards or FAQs.
PEOPLE_ENTITIES = {"job", "professional"}


def _describe(state: dict[str, Any]) -> dict[str, Any]:
    location = state.get("location") or {}
    return {
        "entity": state.get("entity"),
        "keywords": list(state.get("keywords") or []),
        "location": {k: v for k, v in location.items() if v},
        "filters": dict(state.get("filters") or {}),
    }


def apply_intent(state: dict[str, Any], intent: TurnIntent) -> dict[str, Any]:
    """Apply one message to the search state (pure) according to its transition.

    new_search     explicit new request or new domain: nothing is inherited
    entity_switch  "show professionals instead": location and compatible
                   keywords/filters are kept, incompatible ones discarded
    modification   refinements ("only management", "with accommodation",
                   "actually Abu Dhabi", "remove the location")
    clarification_answer / continuation: fill or keep the current search
    """
    new = copy.deepcopy(state)
    before = _describe(state)
    transition = intent.transition or ("new_search" if intent.fresh else "modification")
    inherited: list[str] = []
    discarded: list[str] = []

    if transition == "new_search":
        fresh = empty_state()
        for key in SEARCH_FIELDS:
            new[key] = copy.deepcopy(fresh.get(key))
        discarded = [
            key
            for key, value in before.items()
            if value
            and key != "entity"
            and (not isinstance(value, dict) or any(value.values()))
        ]
        if before["entity"] and before["entity"] != intent.set_entity:
            discarded.append("entity")
    filters: dict[str, Any] = dict(new.get("filters") or {})
    strict: list[str] = list(new.get("strict_filters") or [])
    if intent.clear_filters:
        filters, strict = {}, []

    if intent.set_sort is not None:
        new["sort"] = None if intent.set_sort == "relevance" else intent.set_sort
    if intent.changes_search():
        new["module_base"] = None
    if intent.set_entity:
        new["module"] = None

    if intent.set_entity and intent.set_entity != new.get("entity"):
        previous = new.get("entity")
        new["entity"] = intent.set_entity
        new["related"] = new["related_role"] = None
        if previous and transition == "entity_switch":
            # Filter lifetime: keep only filters that exist for the new entity.
            kept = {
                k: v for k, v in filters.items() if filter_applies(intent.set_entity, k)
            }
            discarded += [f"filters.{k}" for k in filters if k not in kept]
            filters = kept
            # "only management positions" restricted the previous entity; it
            # becomes a preference for the new one.
            strict = []
            if not (
                previous in PEOPLE_ENTITIES and intent.set_entity in PEOPLE_ENTITIES
            ):
                if new.get("keywords"):
                    discarded.append("keywords")
                new["keywords"] = []
            inherited += [k for k in ("keywords", "location") if before.get(k)]
            inherited += [f"filters.{k}" for k in filters]
            new["pending"] = None
            new["location_asked"] = False

    if intent.remove_location:
        new["location"] = {"city": None, "country": None, "raw": None}
        new["location_any"] = True
    if intent.set_location:
        new["location"] = {
            "city": intent.set_location.get("city"),
            "country": intent.set_location.get("country"),
            "raw": intent.set_location.get("raw"),
        }
        new["location_any"] = False

    if intent.set_keywords is not None:
        new["keywords"] = list(intent.set_keywords)[:12]
    elif intent.add_keywords:
        new["keywords"] = list(
            dict.fromkeys([*(new.get("keywords") or []), *intent.add_keywords])
        )[:12]

    for key in list(intent.remove_filters):
        for other in filter_rules.RANGE_NAMES.get(key, ()):
            if other not in intent.remove_filters:
                intent.remove_filters.append(other)
    for key in intent.remove_filters:
        filters.pop(key, None)
        if key in strict:
            strict.remove(key)

    for group in filter_rules.RANGES:
        # A new range replaces the old one: "under 5 years" after "10+".
        if set(group) & set(intent.set_filters):
            for key in group:
                filters.pop(key, None)
    for key, value in intent.set_filters.items():
        if key == "mentions" and filters.get(key):
            # Every requirement stays: "luxury hotels", then "5-star".
            value = list(dict.fromkeys(
                [*filter_rules.values_of(filters[key]), *filter_rules.values_of(value)]
            ))[:4]
        filters[key] = value
        if key in intent.strict_filters:
            if key not in strict:
                strict.append(key)
        elif key in strict:
            strict.remove(key)

    new["filters"] = filters
    new["strict_filters"] = [key for key in strict if key in filters]

    # A pending clarification is satisfied once its field is present.
    pending = new.get("pending") or {}
    if pending.get("field") == "keywords" and (
        new.get("keywords") or filters.get("department") or filters.get("industry")
    ):
        new["pending"] = None
    elif pending.get("field") == "location" and (
        has_location(new) or new.get("location_any")
    ):
        new["pending"] = None

    if transition in {"modification", "clarification_answer", "continuation"}:
        after = _describe(new)
        inherited = [
            k
            for k in ("entity", "keywords", "location", "filters")
            if before.get(k) and before[k] == after[k]
        ]
    if intent.plan is not None and intent.plan.related and transition == "new_search":
        new["related"], new["related_role"] = (
            intent.plan.related,
            intent.plan.related_role,
        )

    new["last_transition"] = {
        "transition": transition,
        "reason": intent.transition_reason,
        "is_new_search": transition == "new_search",
        "is_context_continuation": transition
        in {"modification", "continuation", "clarification_answer"},
        "inherited": inherited,
        "discarded": discarded,
        "previous": before,
    }

    topic = topic_signature(new)
    if topic != new.get("topic"):
        new["topic"] = topic
        new["shown"] = []
    return new


def to_plan(state: dict[str, Any]) -> SearchPlan:
    """Build a search plan from authoritative state (no text re-parsing)."""
    filters = dict(state.get("filters") or {})
    location = state.get("location") or {}
    city = location.get("city")
    # A known city implies its country; searching the city alone keeps
    # documents that only carry a country code.
    country = None if city else location.get("country")
    plan = SearchPlan(
        intent="search",
        entity=state.get("entity"),
        keywords=list(state.get("keywords") or []),
        city=city,
        country=country,
        experience=filters.get("experience"),
        level=filters.get("level"),
        department=filters.get("department"),
        industry=filters.get("industry"),
        category=filters.get("category"),
        filters={k: v for k, v in filters.items() if k in REPO_FILTER_KEYS},
        explicit_location=bool(city or location.get("country") or location.get("raw")),
        entity_source="state",
        location_text=location.get("raw"),
        strict_filters=[k for k in (state.get("strict_filters") or []) if k in filters],
    )
    plan.related = state.get("related")
    plan.related_role = state.get("related_role")
    plan.original_query = " ".join(plan.keywords)
    return plan


# ---------------------------------------------------------------------------
# Structured changes (module chips, quick replies, scope buttons)
# ---------------------------------------------------------------------------

MODULES = ("job", "company", "professional", "product", "event", "article")
TOPIC_FILTERS = ("industry", "department", "category")


def switch_module(state: dict[str, Any], module: str) -> dict[str, Any]:
    """Same request, another module: query, place and filters are kept.

    Filters the target module does not have are set aside, not lost: every
    switch starts from the search as the user described it, so going back
    restores them. A topic the module has no field for ("hotel" on products)
    is searched as text instead.
    """
    new = copy.deepcopy(state)
    base = copy.deepcopy(new.get("module_base")) or {
        "keywords": list(new.get("keywords") or []),
        "filters": dict(new.get("filters") or {}),
        "strict_filters": list(new.get("strict_filters") or []),
        "sort": new.get("sort"),
    }
    entity = None if module == "all" else module
    keywords = list(base["keywords"])
    filters = {}
    for key, value in base["filters"].items():
        if entity is None:
            # Modules store topics in different fields: search them as text.
            keep = key == "level"
        else:
            keep = filter_applies(entity, key)
        if keep:
            filters[key] = value
        elif key in TOPIC_FILTERS:
            keywords += [
                v for v in filter_rules.values_of(value) if isinstance(v, str) and v not in keywords
            ]
    new.update(
        {
            "module_base": base,
            "module": "all" if entity is None else None,
            "entity": entity,
            "entity_source": "module",
            "keywords": keywords[:12],
            "filters": filters,
            "strict_filters": [k for k in base["strict_filters"] if k in filters],
            "sort": base.get("sort") if base.get("sort") != "salary_high" or entity == "job" else None,
            "related": None,
            "related_role": None,
            "pending": None,
        }
    )
    new["topic"] = topic_signature(new)
    new["last_transition"] = _structured_transition(
        state, new, "entity_switch", f"module changed to {module}"
    )
    return new


def change_filters(
    state: dict[str, Any],
    *,
    set_filters: dict[str, Any] | None = None,
    remove: list[str] | None = None,
    clear: bool = False,
) -> dict[str, Any]:
    """Add or remove filters chosen in the interface (always required)."""
    new = copy.deepcopy(state)
    filters = dict(new.get("filters") or {})
    strict = list(new.get("strict_filters") or [])
    removed = set(filters) if clear else set(remove or [])
    for name in list(removed):
        removed |= set(filter_rules.RANGE_NAMES.get(name, ()))
    for key in removed:
        filters.pop(key, None)
    if "keywords" in removed:
        new["keywords"] = []
    if "location" in removed:
        new["location"] = {"city": None, "country": None, "raw": None}
        new["location_any"] = True
    if "sort" in removed or clear:
        new["sort"] = None
    # A range replaces the previous range completely.
    for group in filter_rules.RANGES:
        if set(set_filters or {}) & set(group):
            for key in group:
                filters.pop(key, None)
    for key, value in (set_filters or {}).items():
        filters[key] = value
        if key not in strict:
            strict.append(key)
    new["filters"] = filters
    new["strict_filters"] = [k for k in strict if k in filters]
    new["module_base"] = None
    new["pending"] = None
    new["topic"] = topic_signature(new)
    new["last_transition"] = _structured_transition(
        state, new, "modification", "filters changed in the interface"
    )
    return new


def change_scope(
    state: dict[str, Any], scope: str, city: str | None, country: str | None
) -> dict[str, Any]:
    """Dubai only / entire UAE / worldwide."""
    new = copy.deepcopy(state)
    if scope == "worldwide":
        new["location"] = {"city": None, "country": None, "raw": None}
        new["location_any"] = True
    else:
        new["location"] = {
            "city": city if scope == "city" else None,
            "country": country,
            "raw": None,
        }
        new["location_any"] = False
    new["pending"] = None
    new["topic"] = topic_signature(new)
    new["last_transition"] = _structured_transition(
        state, new, "modification", f"location scope changed to {scope}"
    )
    return new


def _structured_transition(
    before: dict[str, Any], after: dict[str, Any], transition: str, reason: str
) -> dict[str, Any]:
    old, now = _describe(before), _describe(after)
    return {
        "transition": transition,
        "reason": reason,
        "is_new_search": False,
        "is_context_continuation": True,
        "inherited": [k for k in old if old[k] and old[k] == now[k]],
        "discarded": [k for k in old if old[k] and not now[k]],
    }


# ---------------------------------------------------------------------------
# Recent searches
# ---------------------------------------------------------------------------


def snapshot_search(state: dict[str, Any]) -> None:
    """Remember the current result list among the recent searches."""
    sid = state.get("search_id")
    if not sid:
        return
    entry = {key: copy.deepcopy(state.get(key)) for key in SNAPSHOT_FIELDS}
    entry["module_base"] = None
    kept = [s for s in state.get("searches") or [] if s.get("search_id") != sid]
    state["searches"] = [*kept, entry][-MAX_SEARCHES:]


def restore_search(state: dict[str, Any], search_id: str) -> bool:
    """Make a recent search the current one. False when it is not kept."""
    if state.get("search_id") == search_id:
        return True
    entry = next(
        (s for s in state.get("searches") or [] if s.get("search_id") == search_id), None
    )
    if entry is None:
        return False
    snapshot_search(state)
    for key in SNAPSHOT_FIELDS:
        state[key] = copy.deepcopy(entry.get(key))
    state["pending"] = None
    state["current_list"] = list(state.get("shown") or [])
    return True


# ---------------------------------------------------------------------------
# Result history
# ---------------------------------------------------------------------------


def history_entry(
    result: dict[str, Any], *, turn: int, position: int, related: bool = False
) -> dict[str, Any]:
    location = result.get("location") or {}
    return {
        "key": f"{result.get('entity_type')}:{result.get('entity_id')}",
        "entity_type": result.get("entity_type"),
        "entity_id": str(result.get("entity_id") or ""),
        "doc_id": str(result.get("doc_id") or ""),
        "title": result.get("title"),
        "url": result.get("url"),
        "company": result.get("company"),
        "city": location.get("city"),
        "country": location.get("country"),
        "turn": turn,
        "position": position,
        "related": related,
    }


def record_results(
    state: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    related: bool = False,
    mark_shown: bool = True,
    append: bool = False,
) -> list[dict[str, Any]]:
    """Store a displayed page and return its history entries.

    ``append=True`` continues the numbering of the current search ("show me
    more" -> #6..#10); otherwise the page starts a new numbered list.
    """
    turn = int(state.get("turn") or 0)
    current = list(state.get("current_list") or []) if append else []
    offset = len(current)
    entries = [
        history_entry(r, turn=turn, position=offset + i + 1, related=related)
        for i, r in enumerate(results)
    ]
    keys = [entry["key"] for entry in entries]
    state["last_results"] = keys
    # Numbers are positions in this list, so it is as long as paging can go;
    # full reference entries are kept for the most recent records only.
    state["current_list"] = (current + [k for k in keys if k not in current])[
        : settings.chat_max_shown
    ]
    history = [
        h for h in (state.get("result_history") or []) if h.get("key") not in set(keys)
    ]
    history.extend(entries)
    state["result_history"] = history[-settings.chat_max_history :]
    if mark_shown:
        shown = list(state.get("shown") or [])
        shown.extend(k for k in keys if k not in shown)
        state["shown"] = shown[-settings.chat_max_shown :]
    return entries


def history_lookup(state: dict[str, Any], key: str | None) -> dict[str, Any] | None:
    if not key:
        return None
    for entry in reversed(state.get("result_history") or []):
        if entry.get("key") == key:
            return entry
    return None


def numbered_list(state: dict[str, Any]) -> list[dict[str, Any]]:
    keys = state.get("current_list") or state.get("last_results") or []
    known = {e.get("key"): e for e in state.get("result_history") or []}
    # Migrated records use "<type>:<id>" as _id, so an entry that fell out of
    # the bounded history can still be loaded by its key.
    return [
        known.get(key)
        or {
            "key": key,
            "entity_type": str(key).partition(":")[0],
            "entity_id": str(key).partition(":")[2],
            "doc_id": key,
            "title": None,
            "position": index,
        }
        for index, key in enumerate(keys, 1)
    ]


def latest_page(state: dict[str, Any]) -> list[dict[str, Any]]:
    entries = [history_lookup(state, key) for key in state.get("last_results") or []]
    return [entry for entry in entries if entry]


def resolve_refs(state: dict[str, Any], intent: TurnIntent) -> list[dict[str, Any]]:
    """Resolve references deterministically - never by the LLM.

    Ordinals ("the second one", "the first three") use the numbering shown to
    the user for the current search, including "show me more" pages. "these"
    means the page shown last. "that one" / "it" is the result discussed last
    (focus); "the previous one" the one before it.
    """
    numbered = numbered_list(state)
    last = latest_page(state)
    mode = intent.ref_mode
    if mode in {"ordinal", "last"}:
        resolved = []
        for index in intent.refs:
            position = index if index >= 0 else len(numbered) + index
            if 0 <= position < len(numbered):
                resolved.append(numbered[position])
            else:
                return []
        return resolved
    if mode == "focus":
        entry = history_lookup(state, state.get("focus"))
        return [entry] if entry else last[:1]
    if mode == "previous":
        entry = history_lookup(state, state.get("previous_focus")) or history_lookup(
            state, state.get("focus")
        )
        return [entry] if entry else []
    # "these", "them", or nothing specific: the whole latest list.
    return last


def set_focus(state: dict[str, Any], key: str) -> None:
    if state.get("focus") != key:
        state["previous_focus"] = state.get("focus")
        state["focus"] = key
