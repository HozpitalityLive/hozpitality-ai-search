"""Platform features of Hozpitality AI chat beyond plain search.

Every function here is deterministic and grounded in Hozpitality records:

* "Jobs for me" from the signed-in member's own profile.
* Market insights: exact counts and top hiring companies (database aggregates).
* Package advisor from the package FAQ records.
* "How do I ..." answers with links to the real site pages.
* Awards voting / nomination dates.
* Interview preparation grounded on one job record.
* Job alerts built from the role/department ids of real matching jobs.
* Supplier request-for-quote drafts (the member reviews and sends them on the
  product page; nothing is sent from the chat).
* Edits to a job draft ("make it part time") and questions in Arabic or Hindi.

The chat never writes to the database: alerts, enquiries and job posts are
created by the member's own click in the site, through the site's own APIs.
"""

from __future__ import annotations

import re
from typing import Any

from . import job_draft

# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

MY_JOBS_RE = re.compile(
    r"\b(?:jobs?|vacanc\w*|openings?|roles?|positions?)\b[^.?!]*?"
    r"\b(?:for me|fits? me|suits? me|matching me|match(?:es|ing)? my (?:profile|cv|resume|skills)"
    r"|based on my (?:profile|cv|resume|skills|experience)|for my (?:profile|skills|experience))\b"
    r"|\brecommend(?:ed)?\s+(?:me\s+)?(?:some\s+)?jobs?\b"
    r"|\bjobs?\s+i\s+(?:can|should|could)\s+apply\b"
    r"|\bmy\s+(?:job\s+)?matches\b",
    re.I,
)

COUNT_RE = re.compile(r"^\s*(?:how\s+many|number\s+of|count\s+of|total\s+(?:number\s+of\s+)?)\s+(?P<rest>.+)$", re.I)
_COUNT_NOISE_RE = re.compile(
    r"\b(?:are|is|there|currently|right now|now|today|open|available|listed|live|posted|"
    r"on hozpitality|hozpitality|do you have|you have)\b",
    re.I,
)

TOP_HIRING_RE = re.compile(
    r"\b(?:top|which|what|biggest|most active|leading|best)\b[^?.!]*\b(?:companies|employers|hotels|brands|recruiters)\b[^?.!]*\bhiring\b"
    r"|\bwho(?:'s|\s+is|\s+are)?\s+hiring\b"
    r"|\btop\s+hiring\b"
    r"|\bhiring\s+the\s+most\b",
    re.I,
)
_TOP_HIRING_NOISE_RE = re.compile(
    r"\b(?:top|which|what|biggest|most active|most|leading|best|companies|company|employers|brands|"
    r"recruiters|are|is|who's|who|hiring|the|currently|right now|now|for|on hozpitality)\b",
    re.I,
)

PACKAGE_RE = re.compile(
    r"\b(?:packages?|plans?|pricing|subscriptions?|membership|hozpitality pro|pro account|"
    r"pro package|upgrade)\b",
    re.I,
)
_PRICE_RE = re.compile(r"\b(?:price|prices|cost|costs|how much|fee|fees|charges?)\b", re.I)
_PLATFORM_RE = re.compile(r"\b(?:post(?:ing)?|account|hozpitality|pro|plan|package|profile|listing)\b", re.I)
_PRODUCT_CONTEXT_RE = re.compile(r"\b(?:products?|equipment|suppliers?|buy|towels?|linen|ovens?)\b", re.I)

ALERT_RE = re.compile(
    r"\b(?:alert|notify|email|inform)\s+me\b[^.?!]*\b(?:when|if|about|of|for)\b"
    r"|\blet\s+me\s+know\s+(?:when|if)\b"
    r"|\b(?:create|set up|setup|make|add|start)\s+(?:an?\s+|my\s+)?(?:job\s+)?alerts?\b"
    r"|\bjob alerts?\s+for\b",
    re.I,
)
_ALERT_NOISE_RE = re.compile(
    r"\b(?:alert|notify|email|inform)\s+me\b|\blet\s+me\s+know\b|\b(?:create|set up|setup|make|add|start)\b|"
    r"\b(?:an?|my|job alerts?|alerts?|when|if|about|of|new|appear|appears|are posted|is posted|"
    r"get posted|posted|open up|opens|come up|comes up|there is|there are|please|ones?|them|these|"
    r"those|similar|like this|like these|like that)\b",
    re.I,
)

PREP_RE = re.compile(
    r"\b(?:prepare|preparation|prep|get ready)\b[^.?!]*\binterview\b"
    r"|\binterview\s+(?:tips|questions|advice|preparation|prep)\b"
    r"|\b(?:cv|resume)\s+(?:tips|advice|help)\b"
    r"|\b(?:improve|tailor|update)\s+my\s+(?:cv|resume)\b"
    r"|\b(?:prepare|get ready)\s+(?:myself\s+)?for\s+(?:the|this|that|it)\b(?!\s+(?:event|award|conference))",
    re.I,
)

AWARD_RE = re.compile(
    r"\b(?:vote|voting|votes|nominat\w*)\b[^.?!]*\b(?:awards?|close|closes|end|ends|open|deadline|start)?"
    r"|\bawards?\b[^.?!]*\b(?:vote|voting|nominat\w*|deadline|close|closes|winners?|when)\b",
    re.I,
)

RFQ_RE = re.compile(
    r"\b(?:i|we)\s+(?:need|want|require|am looking for|are looking for|'m looking for|"
    r"would like)\s+(?:to\s+(?:buy|order|source|purchase)\s+)?(?P<qty>\d[\d,]*)\s+(?P<item>[a-z][a-z &/'-]{2,60}?)"
    r"(?=\s+(?:for|in|at|delivered|by|to|from|within)\b|[,.!?]|$)"
    r"|\b(?:quote|quotation|rfq|price quote)\s+for\s+(?P<qty2>\d[\d,]*)?\s*(?P<item2>[a-z][a-z &/'-]{2,60}?)"
    r"(?=\s+(?:for|in|at|delivered|by|to|from|within)\b|[,.!?]|$)",
    re.I,
)

_ARABIC_RE = re.compile(r"[؀-ۿ]")
_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")

DRAFT_EDIT_RE = re.compile(
    r"^\s*(?:please\s+)?(?:make\s+it|change|set|update|switch|add|remove|it'?s|it\s+is|"
    r"also|and|call\s+it|rename\s+it|move\s+it|the\s+(?:salary|title|location|city))\b",
    re.I,
)


def is_my_jobs(message: str) -> bool:
    return bool(MY_JOBS_RE.search(message or ""))


def count_query(message: str) -> str | None:
    """'How many chef jobs are open in UAE?' -> 'chef jobs in UAE'."""
    match = COUNT_RE.match((message or "").strip().rstrip("?!. "))
    if not match:
        return None
    rest = _COUNT_NOISE_RE.sub(" ", match.group("rest"))
    rest = " ".join(rest.split()).strip(" ,")
    return rest or None


def top_hiring_query(message: str) -> str | None:
    """Role/location part of 'Which companies are hiring chefs in Dubai?'.

    Returns "" when the question names no role or place."""
    if not TOP_HIRING_RE.search(message or ""):
        return None
    if re.search(r"\b(?:these|those|them|that|this|they)\b", message or "", re.I):
        return None  # a follow-up on the current results (related_entity)
    rest = _TOP_HIRING_NOISE_RE.sub(" ", (message or "").rstrip("?!. "))
    rest = re.sub(r"\bjobs?\b", " ", rest, flags=re.I)
    return " ".join(rest.split()).strip(" ,")


def is_package_question(message: str) -> bool:
    text = message or ""
    if PACKAGE_RE.search(text):
        return not (_PRODUCT_CONTEXT_RE.search(text) and not re.search(r"\b(?:plan|package|subscription)\b", text, re.I))
    return bool(_PRICE_RE.search(text) and _PLATFORM_RE.search(text) and not _PRODUCT_CONTEXT_RE.search(text))


def alert_query(message: str) -> str | None:
    if not ALERT_RE.search(message or ""):
        return None
    rest = _ALERT_NOISE_RE.sub(" ", (message or "").rstrip("?!. "))
    return " ".join(rest.split()).strip(" ,") or ""


def is_prep(message: str) -> bool:
    return bool(PREP_RE.search(message or ""))


def is_award_question(message: str) -> bool:
    return bool(AWARD_RE.search(message or ""))


def rfq(message: str) -> dict[str, Any] | None:
    match = RFQ_RE.search(message or "")
    if not match:
        return None
    item = (match.group("item") or match.group("item2") or "").strip(" '-")
    qty = (match.group("qty") or match.group("qty2") or "").replace(",", "")
    if not item or item.casefold() in {"jobs", "job", "staff", "people", "employees", "candidates"}:
        return None
    return {"item": item, "quantity": int(qty) if qty.isdigit() else None}


def script_language(message: str) -> str | None:
    if _ARABIC_RE.search(message or ""):
        return "Arabic"
    if _DEVANAGARI_RE.search(message or ""):
        return "Hindi"
    return None


# ---------------------------------------------------------------------------
# "How do I ...?" -> the real page on the site
# ---------------------------------------------------------------------------

HOWTO_RE = re.compile(
    r"\b(?:how\s+(?:do|can|should|would)\s+(?:i|we)|how\s+to|where\s+(?:do|can|is|are)|"
    r"i\s+want\s+to|help\s+me|is\s+it\s+possible\s+to|can\s+i)\b",
    re.I,
)

# (pattern, label, path). Paths are existing routes of hozpitality.com.
HOWTO_LINKS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bpost(?:ing)?\s+(?:a\s+|new\s+)?(?:job|vacanc)", re.I), "Post a job", "/dashboard/post-job"),
    (re.compile(r"\b(?:edit|manage|renew|close|delete)\s+(?:my\s+)?(?:posted\s+)?jobs?\b", re.I), "Manage jobs", "/dashboard/manage-jobs"),
    (re.compile(r"\b(?:see|view|check|find)\s+(?:the\s+)?(?:job\s+)?applica(?:tions|nts)\b(?!.*\bi\b)", re.I), "Job applications", "/dashboard/job-applications"),
    (re.compile(r"\b(?:jobs?\s+i\s+applied|applied\s+jobs|my\s+applications)\b", re.I), "Applied jobs", "/dashboard/applied-jobs"),
    (re.compile(r"\b(?:verif\w+|blue\s+tick)\b", re.I), "Verification", "/dashboard/verification"),
    (re.compile(r"\bbuy\s+credits?\b|\bcredits?\b", re.I), "Buy credits", "/buy-credits"),
    (re.compile(r"\b(?:add|sell|list|upload)\s+(?:a\s+|my\s+)?products?\b", re.I), "Add a product", "/dashboard/add-product"),
    (re.compile(r"\b(?:add|create|post|list)\s+(?:an?\s+)?event\b", re.I), "Add an event", "/dashboard/add-event"),
    (re.compile(r"\b(?:write|publish|post|add)\s+(?:an?\s+)?(?:article|blog|news)\b", re.I), "Write an article", "/dashboard/add-articles"),
    (re.compile(r"\b(?:edit|update|change|complete|improve)\s+(?:my\s+)?profile\b", re.I), "Edit profile", "/dashboard/manage-profile"),
    (re.compile(r"\bchange\s+(?:my\s+)?password\b", re.I), "Change password", "/dashboard/change-password"),
    (re.compile(r"\b(?:messages?|messaging|inbox|chat\s+with)\b", re.I), "Messages", "/dashboard/messaging"),
    (re.compile(r"\b(?:contact|reach)\s+(?:hozpitality|support|the team|you)\b|\bcustomer\s+support\b", re.I), "Contact us", "/contact-us"),
    (re.compile(r"\b(?:nominat\w*|awards?)\b", re.I), "Awards", "/awards"),
    (re.compile(r"\bevents?\b", re.I), "Events", "/events"),
    (re.compile(r"\b(?:sign\s*up|register|create\s+(?:an?\s+)?account)\b", re.I), "Register", "/register"),
)


def howto_links(message: str) -> list[dict[str, str]]:
    text = message or ""
    if not (HOWTO_RE.search(text) or text.strip().endswith("?")):
        return []
    links: list[dict[str, str]] = []
    for pattern, label, url in HOWTO_LINKS:
        if pattern.search(text) and all(link["url"] != url for link in links):
            links.append({"label": label, "url": url})
    return links[:2]


# ---------------------------------------------------------------------------
# Packages
# ---------------------------------------------------------------------------

_PLAN_KEYS = (
    ("enterprise", re.compile(r"\benterprise\b", re.I)),
    ("growth", re.compile(r"\bgrowth\b", re.I)),
    ("starter", re.compile(r"\bstarter\b", re.I)),
    ("free-company", re.compile(r"\bfree\b", re.I)),
    ("pro", re.compile(r"\b(?:pro|professionals?|candidates?|job seekers?|jobseekers?)\b", re.I)),
)
_POST_JOBS_RE = re.compile(r"\bpost(?:ing)?\b[^.?!]*\bjobs?\b|\bjobs?\s+post(?:s|ing)?\b", re.I)


def _monthly(details: dict[str, Any]) -> str | None:
    for plan in details.get("plans") or []:
        if isinstance(plan, dict) and plan.get("period") == "monthly" and plan.get("price") is not None:
            return f"{plan.get('currency') or 'USD'} {plan['price']}/month"
    return None


def package_answer(message: str, docs: list[dict[str, Any]]) -> str | None:
    """Answer from the package FAQ records only."""
    by_slug: dict[str, dict[str, Any]] = {}
    overview = None
    for doc in docs:
        details = doc.get("package_details") or {}
        if details.get("type") == "package_overview":
            overview = doc
        elif details.get("slug"):
            by_slug[str(details["slug"])] = doc
    if not by_slug and not overview:
        return None
    text = message or ""
    for slug, pattern in _PLAN_KEYS:
        if pattern.search(text) and slug in by_slug:
            return str(by_slug[slug].get("answer") or "").strip() or None
    company = [by_slug[s] for s in ("free-company", "starter", "growth", "enterprise") if s in by_slug]
    if _POST_JOBS_RE.search(text) and company:
        unlimited = [
            d for d in company
            if "unlimited job posting" in str(d.get("answer") or "").casefold()
            or any("unlimited job posting" in str(i).casefold() for i in (d.get("package_details") or {}).get("included") or [])
        ]
        if unlimited:
            names = [str((d.get("package_details") or {}).get("name")) for d in unlimited]
            paid = [
                f"{(d.get('package_details') or {}).get('name')} from {_monthly(d.get('package_details') or {})}"
                for d in unlimited if _monthly(d.get("package_details") or {})
            ]
            answer = (
                f"You can post as many jobs as you need on any company plan: {_join(names)} "
                "all include unlimited job postings and renewals."
            )
            if paid:
                answer += (
                    f" Paid plans add CV searches, messaging and more job visibility: {_join(paid)}."
                )
            return answer
    lines = []
    for slug in ("pro", "free-company", "starter", "growth", "enterprise"):
        doc = by_slug.get(slug)
        if not doc:
            continue
        details = doc.get("package_details") or {}
        price = _monthly(details)
        who = details.get("best_for") or details.get("audience_label") or ""
        bits = [b for b in (price or ("free" if slug == "free-company" else None), who) if b]
        lines.append(f"- **{details.get('name')}**" + (f": {', '.join(bits)}" if bits else ""))
    intro = str((overview or {}).get("answer") or "").split(". ")[0].strip()
    head = (intro + ".") if intro and not intro.endswith(".") else (intro or "Hozpitality packages:")
    return head + ("\n" + "\n".join(lines) if lines else "")


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------------------
# Insights
# ---------------------------------------------------------------------------

_ENTITY_NOUNS = {
    "job": ("job", "jobs"),
    "professional": ("professional", "professionals"),
    "company": ("company", "companies"),
    "product": ("product", "products"),
    "event": ("event", "events"),
    "article": ("article", "articles"),
    "award": ("award", "awards"),
}


def count_answer(total: int, state: dict[str, Any]) -> str:
    entity = state.get("entity") or "record"
    one, many = _ENTITY_NOUNS.get(entity, (entity, entity + "s"))
    noun = one if total == 1 else many
    keywords = " ".join(state.get("keywords") or [])
    location = state.get("location") or {}
    where = location.get("city") or location.get("country") or location.get("raw")
    live = "open " if entity == "job" else ""
    phrase = f"{keywords} {noun}".strip() if keywords else noun
    place = f" in {where}" if where else ""
    if total == 0:
        return f"There are no {live}{many if not keywords else keywords + ' ' + many} on Hozpitality{place} right now."
    verb = "is" if total == 1 else "are"
    return f"There {verb} {total:,} {live}{phrase} on Hozpitality{place} right now. The cards show the top matches."


def top_companies_answer(rows: list[dict[str, Any]], what: str, place: str | None) -> str:
    where = f" in {place}" if place else ""
    if not rows:
        return f"I couldn't find any companies with open {what}{where} on Hozpitality right now."
    listed = _join([f"{r['name']} ({r['count']})" for r in rows[:8]])
    return f"Companies with the most open {what}{where} on Hozpitality right now: {listed}."


# ---------------------------------------------------------------------------
# Interview preparation (grounded on one job record)
# ---------------------------------------------------------------------------

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_REQ_RE = re.compile(
    r"\b(?:experience|years?|degree|diploma|certificat\w*|knowledge|skills?|able to|ability|"
    r"must|should|require\w*|responsib\w*|fluent|language|english|arabic|haccp|menu|guest)\b",
    re.I,
)


def job_points(result: dict[str, Any], limit: int = 5) -> list[str]:
    text = str(result.get("description") or "")
    points: list[str] = []
    for part in _SENTENCE_RE.split(text):
        sentence = " ".join(part.split()).strip(" -•*")
        if 25 <= len(sentence) <= 220 and _REQ_RE.search(sentence):
            points.append(sentence.rstrip(".") + ".")
        if len(points) >= limit:
            break
    return points


def prep_fallback(result: dict[str, Any]) -> str:
    title = result.get("title") or "this role"
    company = result.get("company")
    meta = result.get("metadata") or {}
    at = f" at {company}" if company else ""
    lines = [f"To prepare for the **{title}** interview{at}:"]
    points = job_points(result, 4)
    if points:
        lines.append("- Be ready with examples for what the job post asks for:")
        lines += [f"  - {p}" for p in points]
    if meta.get("level"):
        level = str(meta["level"])
        level = level if level.casefold().endswith("level") else f"{level} level"
        lines.append(f"- Show you are ready for a {level} role: team size, results, guest scores.")
    if company:
        lines.append(f"- Read the company profile of {company} on Hozpitality and know its brand and properties.")
    lines.append("- Bring an up-to-date CV and two references, and prepare questions about shifts, team and growth.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Job alerts (role/department ids of real matching jobs)
# ---------------------------------------------------------------------------


def alert_offer(docs: list[dict[str, Any]], *, label: str, location: str | None) -> dict[str, Any] | None:
    """Most common role and department ids among real matching jobs.

    The site's daily alert email matches new jobs by role AND department, so
    both are required."""
    roles: dict[int, tuple[int, str]] = {}
    departments: dict[int, tuple[int, str]] = {}
    for doc in docs:
        job = doc.get("job") or {}
        for bucket, key in ((roles, "roles"), (departments, "departments")):
            for item in job.get(key) or []:
                if isinstance(item, dict) and isinstance(item.get("id"), int) and item.get("name"):
                    count, name = bucket.get(item["id"], (0, str(item["name"])))
                    bucket[item["id"]] = (count + 1, name)
    if not roles or not departments:
        return None
    top_roles = sorted(roles.items(), key=lambda kv: -kv[1][0])[:3]
    top_departments = sorted(departments.items(), key=lambda kv: -kv[1][0])[:2]
    return {
        "label": label,
        "text": label,
        "location": location or "",
        "job_role": [rid for rid, _ in top_roles],
        "job_role_names": [name for _, (_, name) in top_roles],
        "job_department": [did for did, _ in top_departments],
        "job_department_names": [name for _, (_, name) in top_departments],
    }


# ---------------------------------------------------------------------------
# Supplier request for quote
# ---------------------------------------------------------------------------


def enquiry_message(request: dict[str, Any], message: str, place: str | None) -> str:
    qty = request.get("quantity")
    item = request["item"]
    where = f" delivered to {place}" if place else ""
    for_what = ""
    for match in re.finditer(r"\bfor\s+(?:an?\s+|our\s+|my\s+)?(?P<what>[a-z0-9 -]{3,60}?)(?=\s+in\b|[,.!?]|$)", message or "", re.I):
        what = match.group("what").strip()
        # "quote for 200 towels" names the item itself, not what it is for.
        if (
            re.search(r"\bquote\b", what, re.I)
            or re.match(r"\d", what)
            or item.casefold() in what.casefold()
        ):
            continue
        for_what = f" for {what}"
        break
    amount = f"{qty:,} " if qty else ""
    return (
        f"Hello, I would like a quotation for {amount}{item}{for_what}{where}. "
        "Please share unit price, minimum order quantity, delivery time and available options. Thank you."
    )


# ---------------------------------------------------------------------------
# Job draft edits
# ---------------------------------------------------------------------------

_TITLE_EDIT_RE = re.compile(r"\b(?:title\s+(?:to|as|is)|call\s+it|rename\s+it\s+(?:to)?)\s+(?:an?\s+)?(?P<title>[a-z][a-z &/'-]{1,60})", re.I)
_LOCATION_EDIT_RE = re.compile(r"\b(?:location|city|move\s+it|based)\s*(?:to|in|is)?\s+(?P<place>[a-z][a-z .'-]{1,40})$|\bin\s+(?P<place2>[a-z][a-z .'-]{1,40})$", re.I)
_ACCOMMODATION_RE = re.compile(r"\baccommodation\b", re.I)
_TRANSPORT_RE = re.compile(r"\btransport(?:ation)?\b", re.I)
_FOOD_RE = re.compile(r"\b(?:meals?|food)\b", re.I)


def is_draft_edit(message: str, state: dict[str, Any]) -> bool:
    if not (state.get("job_draft") or {}).get("job_title"):
        return False
    if job_draft.is_job_request(message):
        return False
    text = message or ""
    if DRAFT_EDIT_RE.match(text):
        return True
    return bool(
        job_draft._employment_type(text) and len(text.split()) <= 4
        or job_draft._salary(text)[0] and len(text.split()) <= 8
    )


def apply_draft_edit(draft: dict[str, str], message: str) -> tuple[dict[str, str], list[str]]:
    """Deterministic edits. Returns the new draft and what changed."""
    new = dict(draft)
    changed: list[str] = []
    text = message or ""
    employment = job_draft._employment_type(text)
    if employment and employment != new.get("employment_type"):
        new["employment_type"] = employment
        changed.append(f"employment type: {employment}")
    salary, currency = job_draft._salary(text)
    if salary:
        new["salary_description"], new["currency"] = salary, currency
        changed.append(f"salary: {salary}")
    title = _TITLE_EDIT_RE.search(text)
    if title:
        value = " ".join(title.group("title").split()).strip(" '-").title()
        new["job_title"] = value
        changed.append(f"title: {value}")
    place = _LOCATION_EDIT_RE.search(text.rstrip("?!. "))
    if place and not title:
        from .query_understanding import understand

        raw = place.group("place") or place.group("place2") or ""
        plan = understand(f"jobs in {raw}")
        if plan.city or plan.country:
            new["job_city"] = plan.city or ""
            new["job_country"] = plan.country or ("" if plan.city else new.get("job_country", ""))
            changed.append("location: " + ", ".join(v for v in (plan.city, plan.country) if v))
    benefits = []
    if _ACCOMMODATION_RE.search(text):
        benefits.append("Accommodation provided")
    if _TRANSPORT_RE.search(text):
        benefits.append("Transportation provided")
    if _FOOD_RE.search(text) and re.search(r"\b(?:add|provide|include|with)\b", text, re.I):
        benefits.append("Meals provided")
    removing = re.search(r"\b(?:remove|without|no)\b", text, re.I)
    desc = new.get("job_desc") or ""
    for benefit in benefits:
        if removing:
            if benefit in desc:
                desc = "\n".join(line for line in desc.split("\n") if line.strip("- ") != benefit)
                changed.append(f"removed {benefit.casefold()}")
        elif benefit not in desc:
            desc = (desc.rstrip() + "\n" if desc.strip() else "Benefits:\n") + f"- {benefit}"
            changed.append(benefit.casefold())
    new["job_desc"] = desc
    return new, changed
