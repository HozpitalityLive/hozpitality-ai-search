"""Compare Anything: which records, what about them, and what follows.

Records are kept as ids and read again for every comparison, so the table is
always current and a record that was removed or hidden cannot be compared.
Names are resolved against stored titles and an ambiguous name is asked about.
Highlights and recommendations are computed from stored values and always say
which criterion they answer: there is no overall winner.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from . import evidence as ev
from .dialogue import COMPARE_FIELD_TERMS, FILLER_WORDS, entity_label, singular
from .normalization import normalize, tokens
from .query_understanding import ENTITY_WORDS, _entity_match
from .security import clean_untrusted_text

MISSING = "Information not available"
ENTITIES = ("company", "professional", "job", "product", "event", "article")
# Names in a sentence usually mean companies first.
NAME_ORDER = ("company", "event", "product", "professional", "article")
MAX_CHOICES = 6
ID_PATTERN = r"^(?:job|professional|company|product|event|article):[A-Za-z0-9_-]{1,64}$"


def available(doc: dict[str, Any]) -> bool:
    """Still public: live, not deleted, not expired."""
    metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    if doc.get("is_live") is False or metadata.get("is_live") is False:
        return False
    if metadata.get("is_active") is False or doc.get("is_active") is False:
        return False
    if doc.get("is_deleted") is True or metadata.get("is_deleted") is True:
        return False
    expiry = ev.parse_date(doc.get("expires_at"))
    return not (expiry and expiry < datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Understanding the request
# ---------------------------------------------------------------------------

_LEAD_RE = re.compile(
    r"^.*?\b(?:compare|comparison\s+(?:of|between)|differences?\s+between|contrast)\s+", re.I
)
_CRITERIA_TAIL_RE = re.compile(
    r"\s+(?:based\s+on|in\s+terms\s+of|according\s+to|by|on\s+the\s+basis\s+of|side\s+by\s+side|for\s+me|please)\b.*$",
    re.I,
)
_SPLIT_RE = re.compile(r"\s*,\s*(?:and\s+)?|\s+(?:and|with|versus|vs\.?|against|to)\s+|\s*&\s*(?=[A-Z])", re.I)
_REFERENCE_WORDS = re.compile(
    r"\b(?:these|those|them|this|that|first|second|third|fourth|fifth|last|top|selected|results?|all|both|it|my|\d+(?:st|nd|rd|th))\b|#|^\d",
    re.I,
)
_LEADING_NOUN_RE = re.compile(
    r"^(?:the\s+)?(?:compan(?:y|ies)|employers?|hotels?\s+groups?|products?|events?|professionals?|candidates?|articles?|jobs?)\s+(?:called\s+|named\s+)?",
    re.I,
)
_TRAILING_NOUN_RE = re.compile(r"\s+(?:compan(?:y|ies)|as\s+employers?|products?|events?|professionals?)$", re.I)


def names_in(text: str) -> tuple[list[str], str | None]:
    """("Marriott", "Hilton") from "Compare Marriott and Hilton", and the module
    when the sentence names one."""
    text = " ".join(text.replace("’", "'").split()).strip(" .!?")
    if _LEAD_RE.search(text):
        body = _LEAD_RE.sub("", text, count=1)
    elif re.search(r"\s(?:versus|vs\.?)\s", text, re.I):
        body = text
    else:
        return [], None
    body = _CRITERIA_TAIL_RE.sub("", body)
    entity = None
    lead = _LEADING_NOUN_RE.match(body)
    if lead:
        entity = _entity_match(lead.group(0))[0] or ("company" if "hotel" in lead.group(0).casefold() else None)
        body = body[lead.end() :]
    tail = _TRAILING_NOUN_RE.search(body)
    if tail:
        entity = entity or _entity_match(tail.group(0))[0]
        body = body[: tail.start()]
    if _REFERENCE_WORDS.search(body):
        return [], None
    parts = [re.sub(r"^(?:the\s+)", "", p.strip(), flags=re.I) for p in _SPLIT_RE.split(body)]
    parts = [p for p in parts if len(p) > 1]
    names = list(dict.fromkeys(parts))
    if len(names) < 2 or any(len(n) > 80 for n in names):
        return [], None
    # "Compare salary and location" names what to compare, not which records.
    if any(re.fullmatch(p, n.casefold()) for n in names for p in COMPARE_FIELD_TERMS.values()):
        return [], None
    return names, entity


_ADD_RE = re.compile(r"\badd\s+(?P<what>.+?)\s+to\s+(?:the\s+|my\s+|this\s+)?comparison\b", re.I)
_REMOVE_RE = re.compile(r"\b(?:remove|drop|take\s+out)\s+(?P<what>.+?)\s+from\s+(?:the\s+|my\s+|this\s+)?comparison\b", re.I)
_CLEAR_RE = re.compile(r"\b(?:clear|cancel|reset|empty)\s+(?:the\s+|my\s+)?comparison\b", re.I)


_BETTER_RE = re.compile(
    r"^(?:so\s+|and\s+|ok\s+)?(?:who|which(?:\s+(?:one|of\s+(?:them|these|those)|\w+))?)\s+(?:is|are|would\s+be|has|have|offers?|pays?|fits?|suits?|looks?)\b"
    r".*\b(?:better|best|more|most|relevant|suitable|suited|fits?|suits?|cheap(?:er|est)|higher|highest|lower|lowest|sooner|earliest|newest|ideal)\b",
    re.I,
)


def asks_which(text: str) -> bool:
    """"Who is better for banquets?" about records on screen."""
    return bool(_BETTER_RE.search(text.strip()))


def named_module(text: str) -> str | None:
    """The module "these professionals" or "the jobs" refers to."""
    match = re.search(r"\b(?:these|those|the|this|both|my)\s+(?:\w+\s+){0,2}?(\w+)\b", text.casefold())
    words = tokens(text.casefold())
    found = [e for e in (_entity_match(w)[0] for w in words) if e]
    return found[0] if match and found and len(set(found)) == 1 else None


def edit_in(text: str) -> tuple[str, str] | None:
    """("add" | "remove" | "clear", what) for a change to the current comparison."""
    if _CLEAR_RE.search(text):
        return "clear", ""
    for kind, pattern in (("add", _ADD_RE), ("remove", _REMOVE_RE)):
        match = pattern.search(text)
        if match:
            return kind, match.group("what").strip(" .!?")
    return None


def query_in(low: str) -> str | None:
    """"executive chef jobs" from "compare the first five executive chef jobs"."""
    match = re.search(
        r"\bcompare\s+(?:the\s+)?(?:first|top)\s+(?:two|three|four|five|[2-9])\s+(?P<rest>.+)$", low
    )
    if not match:
        return None
    rest = _CRITERIA_TAIL_RE.sub("", match.group("rest")).strip()
    words = [w for w in tokens(rest) if w not in FILLER_WORDS]
    nouns = {w for group in ENTITY_WORDS.values() for w in group}
    return rest if [w for w in words if w not in nouns] else None


# ---------------------------------------------------------------------------
# Names -> records
# ---------------------------------------------------------------------------


def choice(doc: dict[str, Any]) -> dict[str, Any]:
    place = ev.location_parts(doc)
    return {
        "id": str(doc.get("_id")),
        "title": clean_untrusted_text(doc.get("title"), 120),
        "location": ", ".join(v for v in (place.get("city"), place.get("country")) if v) or None,
        "category": clean_untrusted_text(ev.category_name(doc), 80) or None,
    }


def resolve_names(
    repository: Any, names: list[str], entity: str | None
) -> dict[str, Any]:
    """Records for the names, all of one module.

    {"entity", "found": {name: doc}, "open": {name: [docs]}, "missing": [names]}
    """
    order = (entity,) if entity in ENTITIES else NAME_ORDER
    best: dict[str, Any] | None = None
    for kind in order:
        found: dict[str, Any] = {}
        unsure: dict[str, list[dict[str, Any]]] = {}
        missing: list[str] = []
        for name in names:
            docs = [d for d in repository.find_by_name(kind, name, limit=MAX_CHOICES * 3) if available(d)]
            exact = [d for d in docs if normalize(str(d.get("title") or "")) == normalize(name)]
            if len(exact) == 1 or len(docs) == 1:
                found[name] = (exact or docs)[0]
            elif docs:
                ranked = sorted(docs, key=lambda d: (d not in exact, len(str(d.get("title") or "")), str(d.get("_id"))))
                unsure[name] = ranked[:MAX_CHOICES]
            else:
                missing.append(name)
        result = {"entity": kind, "found": found, "open": unsure, "missing": missing}
        if not missing:
            return result
        if best is None or len(missing) < len(best["missing"]):
            best = result
    return best or {"entity": entity, "found": {}, "open": {}, "missing": names}


# ---------------------------------------------------------------------------
# Highlights and recommendations
# ---------------------------------------------------------------------------


def _currency_of(doc: dict[str, Any]) -> str | None:
    if doc.get("entity_type") == "product":
        return ev.first_text(ev.nested(doc, "pricing", "currency", "code"))
    pay = ev.pay_range(doc)
    return pay[2] if pay else None


def _price(doc: dict[str, Any]) -> float | None:
    value = ev.nested(doc, "pricing", "price")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _starts(doc: dict[str, Any]) -> float | None:
    parsed = ev.parse_date(doc.get("start_datetime"))
    return parsed.timestamp() if parsed and parsed >= datetime.now(timezone.utc) else None


def _posted(doc: dict[str, Any]) -> float | None:
    parsed = ev.parse_date(ev.posted_date(doc))
    return parsed.timestamp() if parsed else None


# (criterion, label, words that ask for it, field shown, number, biggest wins, needs one currency)
_MEASURES: dict[str, list[tuple]] = {
    "job": [
        ("salary", "Highest stated salary", r"\b(?:salar|pay|paid|money|earn)", "salary",
         lambda d: (ev.pay_range(d) or (None, None))[1], True, True),
        ("experience", "Asks for the least experience", r"\b(?:least|less|lowest|junior|fresher|entry)", "experience",
         lambda d: (ev.required_years(d) or (None,))[0], False, False),
        ("newest", "Posted most recently", r"\b(?:newest|latest|recent)", "date", _posted, True, False),
    ],
    "professional": [
        ("experience", "Most years in dated positions", r"\b(?:experience|senior|seasoned)", "experience",
         ev.career_years, True, False),
    ],
    "company": [
        ("open_jobs", "Most open jobs", r"\b(?:open\s+jobs|hiring|vacanc|job\s+seekers?|jobs)", "open_jobs",
         lambda d: d.get("_open_jobs"), True, False),
    ],
    "product": [
        ("price", "Lowest listed price", r"\b(?:cheap|price|cost|budget|afford)", "price", _price, False, True),
        ("newest", "Listed most recently", r"\b(?:newest|latest|recent)", "date", _posted, True, False),
    ],
    "event": [
        ("soonest", "Starts first", r"\b(?:soon|earliest|next|first)", "starts", _starts, False, False),
    ],
    "article": [
        ("newest", "Published most recently", r"\b(?:newest|latest|recent)", "date", _posted, True, False),
    ],
}


def highlights(docs: list[dict[str, Any]], comparison: dict[str, Any]) -> list[dict[str, Any]]:
    """What stands out per criterion. Ties and single values are not claims."""
    entity = str(docs[0].get("entity_type"))
    out: list[dict[str, Any]] = []
    for key, label, _, field, number, biggest, one_currency in _MEASURES.get(entity, []):
        values = [(number(d), i) for i, d in enumerate(docs)]
        known = [(float(v), i) for v, i in values if v is not None]
        if len(known) < 2:
            continue
        if one_currency and len({_currency_of(docs[i]) for _, i in known}) > 1:
            continue
        ranked = sorted(known, key=lambda pair: pair[0], reverse=biggest)
        if ranked[0][0] == ranked[1][0]:
            continue
        item = comparison["items"][ranked[0][1]]
        out.append(
            {
                "criterion": key, "label": label, "id": item["id"], "title": item["title"],
                "value": item["values"].get(field) or MISSING,
                "compared": len(known), "of": len(docs),
            }
        )
    return out


_WANT_RE = re.compile(
    r"\b(?:relevant|suitable|suited|useful|better|best|good|right|fit(?:s|ting)?|ideal|recommend(?:ed)?)\s+(?:for|to)\s+(?P<want>.+)$"
)
_MINE_RE = re.compile(r"^(?:me|my\s+(?:needs?|requirements?|profile|goals?|career)|us|our\s+\w+)$")
_WHICH_RE = re.compile(r"\bwhich\b|\brecommend\b|\bshould\s+i\b|\bbetter\b|\bbest\b")


def recommendation(
    low: str, docs: list[dict[str, Any]], comparison: dict[str, Any], own_text: Any, requirements: str | None
) -> dict[str, Any] | None:
    """An answer to "which one ...?" that names its criterion, or None when the
    message only asked for a comparison."""
    low = low.strip(" .!?")
    if not _WHICH_RE.search(low):
        return None
    entity = str(docs[0].get("entity_type"))
    match = _WANT_RE.search(low)
    want = match.group("want").strip() if match else None
    if not want:
        found = {h["criterion"]: h for h in highlights(docs, comparison)}
        for key, label, words, field, *_ in _MEASURES.get(entity, []):
            if not re.search(words, low):
                continue
            best = found.get(key)
            if best:
                rest = best["of"] - best["compared"]
                note = f" {rest} of them {'does' if rest == 1 else 'do'} not state it." if rest else ""
                return {"criterion": label, "id": best["id"],
                        "text": f"{label}: {best['title']} ({best['value']}).{note}"}
            return {"criterion": label, "id": None,
                    "text": "The records don't state enough to rank them on that."}
        if any(re.search(p, low) for p in COMPARE_FIELD_TERMS.values()):
            return None  # a question about a field: answered from the table
    if want is None or _MINE_RE.match(want):
        want = requirements
    if not want:
        return {
            "criterion": None, "id": None,
            "text": "That depends on what matters to you. Tell me one requirement, for example "
                    + {"job": "the salary, the location or the experience it asks for",
                       "professional": "a skill or the years of experience",
                       "company": "an industry or how many jobs are open",
                       "product": "the price or what you need it for",
                       "event": "who it is for or when it starts"}.get(entity, "a topic")
                    + ", and I'll check it against these records.",
        }
    words = list(dict.fromkeys(
        singular(t) for t in tokens(want) if t not in FILLER_WORDS and len(t) > 2
    ))[:8]
    if not words:
        return None
    scores = []
    for doc, item in zip(docs, comparison["items"]):
        text = normalize(own_text(doc))
        hits = [w for w in words if re.search(rf"\b{re.escape(w)}", text)]
        scores.append((len(hits), hits, item))
    ranked = sorted(scores, key=lambda s: -s[0])
    shown = " ".join(tokens(want))[:80]
    if not ranked[0][0]:
        return {"criterion": shown, "id": None,
                "text": f"None of these records mention “{shown}”, so I can't say which fits better."}
    top = [s for s in ranked if s[0] == ranked[0][0]]
    listed = " and ".join(ranked[0][1]) if len(ranked[0][1]) < 3 else ", ".join(ranked[0][1])
    if len(top) > 1:
        names = ", ".join(s[2]["title"] for s in top)
        return {"criterion": shown, "id": None,
                "text": f"On “{shown}”, {names} fit equally: their records all mention {listed}."
                if len(top) == len(scores) else
                f"On “{shown}”, {names} fit equally well, and better than the others."}
    best = top[0][2]
    return {"criterion": shown, "id": best["id"],
            "text": f"On “{shown}”, {best['title']} is the closest match: its record mentions {listed}. "
                    "This only reflects what the records say."}


def summary(comparison: dict[str, Any], entity: str) -> str:
    """The differences in one or two sentences, from the table itself."""
    items, fields = comparison["items"], comparison["fields"]
    different = [f["label"].casefold() for f in fields if f.get("different")]
    same = [f["label"].casefold() for f in fields if not f.get("different") and
            all(i["values"][f["key"]] != MISSING for i in items)]
    titles = [str(i["title"]) for i in items]
    text = f"Here are {len(items)} {entity_label(entity, len(items))} side by side: {', '.join(titles[:-1])} and {titles[-1]}."
    if different:
        listed = ", ".join(different[:5])
        text += f" They differ in {listed}."
    if same:
        text += f" Same for all: {', '.join(same[:4])}."
    for item in comparison.get("highlights") or []:
        text += f" {item['label']}: {item['title']} ({item['value']})."
    return text


def edited(ids: list[str], change: str, target: str | None) -> list[str]:
    if change == "clear":
        return []
    if change == "remove":
        return [i for i in ids if i != target]
    return [*ids, target] if target and target not in ids else ids


__all__ = [
    "available", "choice", "edit_in", "edited", "highlights", "names_in", "query_in",
    "recommendation", "resolve_names", "summary",
]
