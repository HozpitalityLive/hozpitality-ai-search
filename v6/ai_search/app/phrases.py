"""Keep job titles whole.

The understanding layer reads "hotel managers" as the keyword "manager" plus an
industry, and "executive chef" as "chef" plus a level. That is right for "hotel
jobs" but loses the title when the words stand together. For clients that show
the applied search, the title is searched as it was written.
"""

from __future__ import annotations

import re
from typing import Any

from .normalization import tokens

# Generic last words of job titles that say nothing about the module on their
# own but, with a word in front, name a person's job ("HR managers").
_JOB_NOUNS = {
    "manager", "director", "supervisor", "executive", "assistant", "officer", "coordinator",
    "attendant", "agent", "engineer", "accountant", "controller", "analyst", "specialist",
    "consultant", "trainer", "cashier", "steward", "stewardess", "host", "hostess", "cook",
    "waiter", "waitress", "bartender", "barista", "housekeeper", "receptionist", "chef",
    "sommelier", "butler", "concierge", "porter", "bellman", "driver", "technician",
    "recruiter", "planner", "buyer", "nurse", "therapist", "lifeguard", "head",
}
_NOT_MODIFIERS = {
    "find", "show", "search", "need", "want", "get", "list", "looking", "look", "for", "me",
    "some", "any", "all", "the", "best", "top", "good", "new", "newest", "latest", "recent",
    "available", "experienced", "verified", "only", "just", "more", "other", "similar", "our",
    "are", "there", "who", "is", "of", "in", "at", "from", "with", "by", "to", "and", "or",
    "hire", "hiring", "job", "jobs", "professional", "professionals", "company", "companies",
    "candidates", "candidate", "years", "year", "currently", "employed", "featured", "please",
    "how", "many", "do", "you", "have", "as", "a", "an", "my", "i", "we", "give", "see",
}
_TOPICS = ("level", "industry", "department")


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def keep_title(state: dict[str, Any], message: str, *, weak_entity: bool) -> None:
    """Put the words in front of a job noun back into the keywords.

    ``weak_entity``: the module was guessed, not named, so a job title may
    decide it (a title alone means people).
    """
    words = [_singular(w) for w in re.findall(r"[a-z0-9&'-]+", message.casefold())]
    keywords = [str(k) for k in state.get("keywords") or []]
    heads = [i for i, w in enumerate(words) if w in _JOB_NOUNS and w in {_singular(k) for k in keywords}]
    if not heads or state.get("related"):
        return
    head = heads[-1]
    place = {
        _singular(t)
        for value in (state.get("location") or {}).values()
        if value
        for t in tokens(str(value))
    }
    start = head
    while start > 0 and words[start - 1] not in _NOT_MODIFIERS | place and not words[start - 1].isdigit():
        start -= 1
        if head - start == 3:
            break
    title = words[start : head + 1]
    if len(title) < 2:
        return
    strict = set(state.get("strict_filters") or [])
    filters = dict(state.get("filters") or {})
    for key in _TOPICS:
        value = filters.get(key)
        if not isinstance(value, str) or key in strict:
            continue
        parts = {_singular(t) for t in re.findall(r"[a-z0-9&]+", value.casefold())}
        # "management" is how the level of a "manager" is stored.
        if parts & set(title) or (key == "level" and value in {"manager", "management"}):
            filters.pop(key)
    rest = [k for k in keywords if _singular(k) not in title]
    state["filters"] = filters
    state["keywords"] = [*title, *rest][:12]
    if weak_entity and state.get("entity") in {None, "company"}:
        state["entity"] = "professional"
        state["entity_source"] = "role"
        state["module"] = None
