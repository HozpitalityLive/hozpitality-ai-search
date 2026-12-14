"""Phase 3 conversational orchestration.

User message
  -> conversation state (MongoDB)
  -> deterministic turn interpretation (dialogue.py)
  -> explicit state merge (state.py)
  -> MongoDB search from state (SearchService.execute_plan)
  -> top 5 real results, result history update
  -> one optional LLM call to phrase the answer (Qwen3 via Ollama)
  -> validated answer, persisted turn

The chat turn is split into prepare() / LLM / finalize() so the WebSocket
endpoint can stream model tokens between the deterministic parts.
"""

from __future__ import annotations

import copy
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import answers, features, job_draft
from .config import settings
from .conversation import ConversationRepository
from .dialogue import ENTITY_LABELS, TurnIntent, entity_label, interpret
from .evidence import company_name, first_text, location_parts, nested
from .observability import (
    current_timings,
    ensure_timings,
    log_event,
    metrics,
    set_conversation_id,
)
from .ollama_client import LlmUnavailable, OllamaChatClient
from .results import result_payload
from .query_understanding import LOCATION_QUESTION, TYPE_QUESTIONS
from .service import SearchService
from .state import (
    apply_intent,
    empty_state,
    has_location,
    has_search,
    history_lookup,
    latest_page,
    normalize_state,
    numbered_list,
    public_state,
    record_results,
    resolve_refs,
    set_focus,
    to_plan,
)
from .security import valid_conversation_id

CONCEPT_FILTERS = {"is_supplier", "industry_context", "supplier_category"}


def _present(value: Any) -> bool:
    if isinstance(value, dict):
        return any(v for v in value.values())
    return bool(value)


ORDINAL_WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}
LOCATION_REQUIRED = {"job", "professional"}


@dataclass
class PreparedTurn:
    conversation_id: str
    version: int | None
    user_message: str
    action: str
    state: dict[str, Any]
    response: dict[str, Any]
    fallback_answer: str
    # Used when the LLM is skipped or fails (code-built, grounded).
    fallback_suggestions: list[str] = field(default_factory=list)
    llm_kind: str | None = None
    llm_messages: list[dict[str, str]] | None = None
    max_tokens: int = 320
    allowed_urls: set[str] = field(default_factory=set)
    allowed_counts: set[int] = field(default_factory=set)
    result_refs: list[str] = field(default_factory=list)
    owner_id: str | None = None
    started: float = field(default_factory=time.perf_counter)


class ChatService:
    """Conversational orchestration over the Phase 2 search service."""

    def __init__(
        self,
        search_service: SearchService,
        conversations: ConversationRepository,
        llm: OllamaChatClient | None = None,
    ):
        self.search = search_service
        self.conversations = conversations
        self.llm = llm or OllamaChatClient()

    # ------------------------------------------------------------------
    # Compatibility helpers (used by routes and older callers)
    # ------------------------------------------------------------------

    @property
    def model(self) -> str:
        return self.llm.model

    @property
    def base_url(self) -> str:
        return self.llm.base_url

    @staticmethod
    def _action(message: str) -> str:
        action = interpret(
            message, {"entity": "job", "keywords": ["x"], "last_results": ["job:1"]}
        ).action
        return {
            "detail": "search",
            "smalltalk": "search",
            "clarify": "search",
            "related_entity": "search",
        }.get(action, action)

    @staticmethod
    def _public_state(state: dict[str, Any]) -> dict[str, Any]:
        return public_state(normalize_state(state))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        limit: int = 5,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        if valid_conversation_id(conversation_id):
            # Serialize turns of one conversation within this worker; the
            # versioned write in finalize() protects across workers.
            with self.conversations.lock(str(conversation_id)):
                return self._chat_once(message, conversation_id, limit, owner_id)
        return self._chat_once(message, conversation_id, limit, owner_id)

    def _chat_once(
        self,
        message: str,
        conversation_id: str | None,
        limit: int,
        owner_id: str | None,
    ) -> dict[str, Any]:
        turn = self.prepare(
            message=message,
            conversation_id=conversation_id,
            limit=limit,
            owner_id=owner_id,
        )
        return self.finalize(turn, self.generate(turn))

    def generate(self, turn: PreparedTurn) -> str | None:
        """Blocking LLM call for the non-streaming path."""
        if not turn.llm_messages:
            return None
        try:
            return self.llm.complete(turn.llm_messages, max_tokens=turn.max_tokens).text
        except LlmUnavailable as exc:
            self.note_fallback(turn, exc.reason)
            return None

    def note_fallback(self, turn: PreparedTurn, reason: str) -> None:
        metrics.incr("llm_fallback")
        metrics.incr(f"llm_fallback_{reason}")
        turn.response["llm"] = {"used": False, "fallback_reason": reason}
        log_event(
            "llm_fallback",
            level=logging.WARNING,
            reason=reason,
            kind=turn.llm_kind,
            action=turn.action,
        )

    def prepare(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        limit: int = 5,
        owner_id: str | None = None,
    ) -> PreparedTurn:
        ensure_timings()
        message = " ".join((message or "").strip().split())[
            : settings.chat_max_message_chars
        ]
        conversation = self.conversations.ensure(conversation_id, owner_id=owner_id)
        cid = conversation["conversation_id"]
        set_conversation_id(cid)
        state = normalize_state(conversation.get("state"))
        history = conversation.get("messages") or []
        version = conversation.get("version")
        limit = min(max(int(limit), 1), settings.max_results)

        original_message = message
        translated = None
        language = features.script_language(message)
        if language:
            translated = self._translate(message)
            if translated:
                message = translated

        intent = interpret(message, state)
        feature = None if (language and not translated) else self._feature_route(message, state)
        if language and not translated:
            intent.action = "language"
        elif feature:
            intent.action = feature
        elif job_draft.is_job_request(message):
            intent.action = "job_draft"
        handler = {
            "language": self._language_fallback,
            "draft_edit": self._draft_edit,
            "my_jobs": self._my_jobs,
            "job_alert": self._job_alert,
            "top_hiring": self._top_hiring,
            "count": self._count,
            "packages": self._packages,
            "rfq": self._rfq,
            "prep": self._prep,
            "awards": self._awards,
            "reset": self._reset,
            "smalltalk": self._smalltalk,
            "clarify": self._clarify_generic,
            "more": self._more,
            "compare": self._compare,
            "detail": self._detail,
            "related_entity": self._related_entity,
            "faq": self._faq,
            "facet": self._facet,
            "job_draft": self._job_draft,
        }.get(intent.action, self._search)

        new_state = copy.deepcopy(state)
        new_state["turn"] = int(new_state.get("turn") or 0) + 1
        if intent.action in {"more", "compare", "detail", "related_entity"}:
            # These act on the current search without changing it.
            intent.transition = "continuation"
            intent.transition_reason = f"'{intent.action}' on the current {state.get('entity') or 'search'} results"
            new_state["last_transition"] = {
                "transition": "continuation",
                "reason": intent.transition_reason,
                "is_new_search": False,
                "is_context_continuation": True,
                "inherited": [
                    k
                    for k in ("entity", "keywords", "location", "filters")
                    if _present(state.get(k))
                ],
                "discarded": [],
            }
        turn = PreparedTurn(
            conversation_id=cid,
            version=version if isinstance(version, int) else 0,
            user_message=message,
            action=intent.action,
            state=new_state,
            response={},
            fallback_answer="",
            owner_id=owner_id,
        )
        handler(turn, intent, state, history, limit)
        self._attach_howto(turn, message)
        if translated:
            turn.response["translated_query"] = {"language": language, "text": translated}
            turn.fallback_answer = f'({language}: "{translated}") {turn.fallback_answer}'.strip()
            turn.user_message = original_message
        turn.response.setdefault("results", [])
        turn.response.setdefault("related_results", [])
        turn.response.setdefault(
            "understanding", self._understanding(intent, turn.state, {})
        )
        turn.response["action"] = turn.action
        turn.response["conversation_id"] = cid
        turn.response["state"] = public_state(turn.state)
        turn.response["references"] = self._references(turn.state)
        turn.response.setdefault("suggestions", self._suggestions(turn))
        turn.result_refs = list(turn.state.get("last_results") or [])
        if turn.llm_messages and turn.llm_kind not in settings.chat_llm_kinds:
            # Answered by code from the search results: exact and instant.
            turn.llm_messages = None
            turn.response["llm"] = {"used": False, "fallback_reason": "deterministic"}
            metrics.incr("llm_skipped_deterministic")
        if turn.llm_messages and not self.llm.enabled:
            # Deterministic-only mode (CHAT_LLM_ENABLED=false or no Ollama
            # configured) is a configuration, not a failure.
            turn.llm_messages = None
            turn.response["llm"] = {"used": False, "fallback_reason": "disabled"}
            metrics.incr("llm_disabled_answers")
        if not turn.llm_messages and not turn.response.get("suggestions"):
            turn.response["suggestions"] = list(turn.fallback_suggestions)
        if not turn.llm_messages:
            turn.response.setdefault("llm", {"used": False, "fallback_reason": "deterministic"})
        return turn

    def finalize(self, turn: PreparedTurn, llm_text: str | None) -> dict[str, Any]:
        answer = None
        if llm_text is not None:
            parsed = answers.validate_response(
                llm_text,
                allowed_urls=turn.allowed_urls,
                allowed_counts=turn.allowed_counts,
            )
            if parsed is None:
                # Backward-compatible path for older/custom LLM deployments that
                # still return plain text. New deployments should return the
                # structured JSON schema above.
                legacy_answer = answers.validate_answer(
                    llm_text,
                    allowed_urls=turn.allowed_urls,
                    allowed_counts=turn.allowed_counts,
                )
                if legacy_answer is None:
                    self.note_fallback(turn, "invalid_output")
                else:
                    answer = legacy_answer
                    turn.response["answer_presentation"] = {
                        "format": "paragraph",
                        "sections": [],
                    }
                    turn.response["suggestions"] = []
                    turn.response["llm"] = {"used": True}
            else:
                answer = parsed["answer"]
                turn.response["answer_presentation"] = parsed["answer_presentation"]
                # LLM suggestions are authoritative for this response. Do not
                # replace them with profile/entity suggestions in the UI.
                turn.response["suggestions"] = parsed["suggestions"]
                turn.response["llm"] = {"used": True}
        elif turn.llm_messages and "llm" not in turn.response:
            self.note_fallback(turn, "no_output")
        if answer is None and not turn.response.get("suggestions"):
            turn.response["suggestions"] = list(turn.fallback_suggestions)
        answer = answer or turn.fallback_answer
        turn.response["answer"] = answer
        turn.response.setdefault(
            "answer_presentation",
            {"format": "paragraph", "sections": []},
        )

        self.conversations.save_turn(
            turn.conversation_id,
            user_message=turn.user_message,
            assistant_message=answer,
            state=turn.state,
            action=turn.action,
            expected_version=turn.version,
            result_refs=turn.result_refs,
        )
        total_ms = round((time.perf_counter() - turn.started) * 1000, 1)
        timings = current_timings()
        metrics.incr("chat_turns")
        metrics.incr(f"chat_action_{turn.action}")
        metrics.observe("chat_ms", total_ms)
        fields: dict[str, Any] = {
            "action": turn.action,
            "results": len(turn.response.get("results") or []),
            "related": len(turn.response.get("related_results") or []),
            "message_chars": len(turn.user_message),
            "llm_used": bool((turn.response.get("llm") or {}).get("used")),
            "fallback_reason": (turn.response.get("llm") or {}).get("fallback_reason"),
            "total_ms": total_ms,
            **timings,
        }
        log_event("chat_turn", **fields)
        return turn.response

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Platform features (features.py): routing and handlers
    # ------------------------------------------------------------------

    @staticmethod
    def _feature_route(message: str, state: dict[str, Any]) -> str | None:
        if features.is_draft_edit(message, state):
            return "draft_edit"
        if job_draft.is_job_request(message):
            return None
        if features.is_my_jobs(message):
            return "my_jobs"
        if features.alert_query(message) is not None:
            return "job_alert"
        if features.top_hiring_query(message) is not None:
            return "top_hiring"
        if features.count_query(message):
            return "count"
        if features.is_package_question(message):
            return "packages"
        if features.rfq(message):
            return "rfq"
        if features.is_prep(message):
            return "prep"
        if features.is_award_question(message):
            return "awards"
        return None

    @property
    def _repo(self) -> Any:
        return self.search.repository

    def _translate(self, message: str) -> str | None:
        """Arabic/Hindi question -> English search request (one short LLM call)."""
        if not self.llm.enabled:
            return None
        messages = [
            {
                "role": "system",
                "content": (
                    "Translate the user's message into a short English request for a hospitality "
                    "jobs and business search. Keep names of places, companies and job titles. "
                    'Return only JSON: {"text": "..."}'
                ),
            },
            {"role": "user", "content": message[:500]},
        ]
        try:
            result = self.llm.complete(
                messages,
                max_tokens=80,
                schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            )
        except Exception:
            metrics.incr("translate_failed")
            return None
        match = re.search(r'"text"\s*:\s*"([^"]{2,200})"', result.text or "")
        text = " ".join((match.group(1) if match else "").split())
        if not text or features.script_language(text):
            return None
        metrics.incr("translated_questions")
        return text

    def _language_fallback(self, turn, intent, state, history, limit) -> None:
        turn.action = "clarify"
        turn.state = {**copy.deepcopy(state), "turn": turn.state.get("turn")}
        turn.fallback_answer = (
            "I can't read that language right now. Please ask in English, for example "
            '"Chef jobs in Dubai" or "Hotel linen suppliers in UAE".'
        )
        turn.response["suggestions"] = ["Chef jobs in Dubai", "Hotel linen suppliers in UAE"]

    def _attach_howto(self, turn: PreparedTurn, message: str) -> None:
        if turn.action not in {"faq", "clarify", "search"} or turn.response.get("actions"):
            return
        links = features.howto_links(message)
        if not links:
            return
        if turn.action == "search" and turn.response.get("results"):
            return
        turn.response["actions"] = links
        if turn.action != "faq" or not turn.response.get("results"):
            turn.action = "faq"
            turn.llm_messages = None
            turn.fallback_answer = (
                f"You can do that from the **{links[0]['label']}** page on Hozpitality. "
                "The button below opens it in a new tab."
            )
            turn.response["suggestions"] = []
            turn.fallback_suggestions = []

    def _run_search_text(self, turn, text: str, state, history, limit) -> TurnIntent:
        """Run a normal search turn for a rewritten request."""
        sub = interpret(text, state)
        if sub.action not in {"search", "clarify"}:
            sub.action = "search"
        self._search(turn, sub, state, history, limit)
        return sub

    def _my_jobs(self, turn, intent, state, history, limit) -> None:
        """Jobs that fit the signed-in member's own profile."""
        if not turn.owner_id:
            turn.action = "clarify"
            turn.fallback_answer = (
                "Log in to Hozpitality and I'll match open jobs to your profile. "
                'Or tell me the role and place, for example "Sous chef jobs in Dubai".'
            )
            turn.response["actions"] = [{"label": "Log in", "url": "/login"}]
            turn.response["suggestions"] = ["Sous chef jobs in Dubai", "Front office jobs in Doha"]
            return
        docs = self._repo.fetch_by_ids([f"professional:{turn.owner_id}"])
        profile = docs[0] if docs else None
        role = first_text(nested(profile, "professional", "job_role")) if profile else None
        if not role:
            turn.action = "clarify"
            turn.fallback_answer = (
                "Your Hozpitality profile doesn't have a job role yet, so I can't match jobs to it. "
                'Add your role to your profile, or tell me what you are looking for, e.g. "Waiter jobs in Dubai".'
            )
            turn.response["actions"] = [{"label": "Edit profile", "url": "/dashboard/manage-profile"}]
            return
        place = location_parts(profile).get("country")
        text = f"{role} jobs in {place}" if place else f"{role} jobs anywhere"
        self._run_search_text(turn, text, state, history, limit)
        where = f" in {place}" if place else ""
        turn.response["profile_match"] = {"role": role, "country": place}
        turn.fallback_answer = f"Based on your profile ({role}{where}): {turn.fallback_answer}"
        turn.llm_messages = None

    def _count(self, turn, intent, state, history, limit) -> None:
        """'How many chef jobs are open in UAE?': exact database count."""
        text = features.count_query(turn.user_message) or turn.user_message
        self._run_search_text(turn, text, state, history, limit)
        if turn.action == "clarify":
            return
        total = int(turn.response.get("total") or 0)
        turn.action = "insight"
        turn.fallback_answer = features.count_answer(total, turn.state)
        turn.llm_messages = None

    def _top_hiring(self, turn, intent, state, history, limit) -> None:
        """Companies with the most open jobs for a role/place (aggregate)."""
        rest = features.top_hiring_query(turn.user_message) or ""
        if rest.casefold().startswith("in "):
            text = f"jobs {rest}"
        elif re.search(r"\s+in\s+", rest):
            text = re.sub(r"\s+in\s+", " jobs in ", rest, count=1)
        else:
            text = f"{rest} jobs".strip()
        sub = interpret(text, state)
        plan = sub.plan
        keywords = " ".join(plan.keywords) if plan else ""
        city = plan.city if plan else None
        country = plan.country if plan else None
        rows = self._repo.top_values(
            keywords, entity="job", path="company.name", city=city, country=country, limit=8
        )
        what = f"{keywords} jobs".strip()
        turn.action = "insight"
        turn.state = {**copy.deepcopy(state), "turn": turn.state.get("turn")}
        turn.fallback_answer = features.top_companies_answer(rows, what, city or country)
        turn.response["facets"] = rows
        where = f" in {city or country}" if (city or country) else ""
        turn.response["suggestions"] = [f"{what} at {r['name']}{where}" for r in rows[:3]]

    def _packages(self, turn, intent, state, history, limit) -> None:
        answer = features.package_answer(turn.user_message, self._repo.package_faqs())
        if not answer:
            turn.action = "faq"
            self._faq(turn, intent, state, history, limit)
            return
        turn.action = "faq"
        turn.state = {**copy.deepcopy(state), "turn": turn.state.get("turn")}
        turn.fallback_answer = answer
        turn.response["actions"] = [{"label": "See all packages", "url": "/packages"}]
        turn.response["suggestions"] = [
            "What is included in Hozpitality Pro?",
            "What does the Free Account include?",
            "What is the Growth Plan?",
        ]

    def _rfq(self, turn, intent, state, history, limit) -> None:
        """Draft a quotation request; the member sends it from a product page."""
        request = features.rfq(turn.user_message) or {}
        item = request.get("item") or ""
        try:
            from .query_understanding import understand

            where = understand(turn.user_message)
            place = where.city or where.country
        except Exception:
            place = None
        self._run_search_text(turn, f"{item} products", state, history, limit)
        message = features.enquiry_message(request, turn.user_message, place)
        turn.action = "rfq"
        turn.response["enquiry_draft"] = {
            "item": item,
            "quantity": request.get("quantity"),
            "message": message,
        }
        products = [
            r for r in (turn.response.get("results") or []) if r.get("entity_type") == "product"
        ]
        if products:
            turn.fallback_answer = (
                f"I drafted a quotation request for {item}. Press **Send request** on a product below: "
                "it opens the product page with your message filled in, so you can review it and send it to the seller."
            )
        else:
            turn.fallback_answer = (
                f"I drafted a quotation request for {item}, but I couldn't find it listed by a supplier yet. "
                "You can copy the request and send it to a supplier from their product page."
            )
        turn.response["suggestions"] = [f"Find {item} suppliers", f"{item} suppliers in UAE"]
        turn.llm_messages = None

    def _prep_target(
        self, turn: PreparedTurn, state: dict[str, Any], intent: TurnIntent
    ) -> dict[str, Any] | None:
        keys: list[str] = []
        try:
            refs = resolve_refs(state, intent) if state.get("last_results") else []
        except Exception:
            refs = []
        keys += [str(r.get("key")) for r in refs if isinstance(r, dict) and r.get("key")]
        for key in (state.get("focus"), *(state.get("last_results") or [])):
            if isinstance(key, str):
                keys.append(key)
        for key in keys:
            if key.startswith("job:"):
                docs = self._repo.fetch_by_ids([key])
                if docs:
                    return result_payload(docs[0], 0.0, [])
        return None

    def _prep(self, turn, intent, state, history, limit) -> None:
        """Interview/CV tips grounded on one job record."""
        turn.state = {**copy.deepcopy(state), "turn": turn.state.get("turn")}
        target = self._prep_target(turn, state, intent)
        if target is None:
            match = re.search(
                r"\b(?:for|as)\s+(?:an?\s+|the\s+|my\s+)?(?P<role>[a-z][a-z &/'-]{2,50}?)\s*(?:interview|role|job|position)?\s*$",
                turn.user_message.rstrip("?!. "),
                re.I,
            )
            role = match.group("role").strip() if match else ""
            role = re.sub(r"\b(?:an?|the|interview|role|job|position)\b", " ", role, flags=re.I).strip()
            if role:
                found = self.search.execute_plan(
                    interpret(f"{role} jobs anywhere", empty_state()).plan,
                    original=role, limit=1, clarify=False,
                )
                items = found.get("results") or []
                target = items[0] if items else None
        turn.action = "prep"
        if target is None:
            turn.fallback_answer = (
                "Which job are you preparing for? Search for it first, then ask "
                '"How do I prepare for the first one?", or name the role, e.g. "Interview tips for a sous chef".'
            )
            return
        turn.response["results"] = [target]
        turn.fallback_answer = features.prep_fallback(target)
        turn.allowed_urls = {target["url"]} if target.get("url") else set()
        numbers = {int(n) for n in re.findall(r"\b\d{1,4}\b", str(target.get("description") or ""))}
        turn.allowed_counts = numbers | set(range(0, 11))
        turn.llm_kind = "prep"
        turn.llm_messages = answers.build_messages(
            "prep",
            user_message=turn.user_message,
            data={"job": {**answers.result_brief(target, 1), "description": str(target.get("description") or "")[:2500], "facts": target.get("metadata") or {}}},
            history=history,
        )
        turn.max_tokens = settings.ollama_max_answer_tokens

    def _awards(self, turn, intent, state, history, limit) -> None:
        """Voting and nomination information from the award records."""
        docs = self._repo.browse(
            entity="award", city=None, country=None, status=None, is_live=True, limit=50
        )
        docs.sort(key=lambda d: (-(int(d.get("year") or 0)), str(d.get("title") or "")))
        voting = [d for d in docs if (d.get("voting") or {}).get("is_active")]
        nominating = [d for d in docs if (d.get("links") or {}).get("nomination")]
        dated = [
            d for d in voting if (d.get("voting") or {}).get("end_date") or (d.get("dates") or {}).get("voting_end")
        ]
        new_state = empty_state()
        for key in ("result_history", "turn"):
            new_state[key] = copy.deepcopy(turn.state.get(key))
        new_state.update({"entity": "award", "entity_source": "awards"})
        turn.state = new_state
        shown = (dated or voting or nominating or docs)[:limit]
        results = [result_payload(d, 0.0, ["awards"]) for d in shown]
        entries = record_results(new_state, results)
        for item, entry in zip(results, entries):
            item["number"] = entry["position"]
        turn.action = "search"
        turn.response.update({"results": results, "total": len(docs)})
        if not docs:
            turn.fallback_answer = "There are no active Hozpitality awards right now."
            return
        parts = []
        if dated:
            closing = []
            for d in dated[:3]:
                end = (d.get("voting") or {}).get("end_date") or (d.get("dates") or {}).get("voting_end")
                closing.append(f"{d.get('title')}: voting closes {str(end)[:10]}")
            parts.append("; ".join(closing) + ".")
        if voting:
            parts.append(f"Voting is open for {len(voting)} active award{'s' if len(voting) != 1 else ''}.")
            if not dated:
                parts.append("The award records don't list a closing date, so check each award's page for the latest deadline.")
        if nominating:
            parts.append(f"{len(nominating)} accept{'s' if len(nominating) == 1 else ''} nominations through the link on its page.")
        turn.fallback_answer = " ".join(parts) or f"There are {len(docs)} active Hozpitality awards."
        turn.response["actions"] = [{"label": "All awards", "url": "/awards"}]

    def _job_alert(self, turn, intent, state, history, limit) -> None:
        """Offer a daily job alert based on real matching jobs (created on the member's click)."""
        rest = features.alert_query(turn.user_message) or ""
        turn.state = {**copy.deepcopy(state), "turn": turn.state.get("turn")}
        keywords, city, country = "", None, None
        if rest:
            text = rest if re.search(r"\bjobs?\b", rest, re.I) else (
                re.sub(r"\s+in\s+", " jobs in ", rest, count=1) if re.search(r"\s+in\s+", rest) else f"{rest} jobs"
            )
            plan = interpret(text, state).plan
            if plan:
                keywords, city, country = " ".join(plan.keywords), plan.city, plan.country
        elif state.get("entity") == "job" and has_search(state):
            keywords = " ".join(state.get("keywords") or [])
            location = state.get("location") or {}
            city, country = location.get("city"), location.get("country")
        turn.action = "job_alert"
        if not keywords:
            turn.fallback_answer = (
                'Which jobs should I alert you about? For example "Alert me about sous chef jobs in Doha".'
            )
            turn.response["suggestions"] = ["Alert me about sous chef jobs in Doha"]
            return
        docs = self._repo.matching_docs(keywords, entity="job", city=city, country=country, limit=50)
        if not docs and (city or country):
            docs = self._repo.matching_docs(keywords, entity="job", limit=50)
        place = city or country
        label = (rest or keywords).strip()
        label = label[:1].upper() + label[1:]
        if not re.search(r"\bjobs?\b", label, re.I):
            label = f"{label} jobs" + (f" in {place}" if place and place.casefold() not in label.casefold() else "")
        offer = features.alert_offer(docs, label=label, location=place)
        if not offer:
            turn.fallback_answer = (
                f"I couldn't find {keywords} jobs to base an alert on. Try a role name, e.g. \"Alert me about waiter jobs\"."
            )
            return
        turn.response["job_alert"] = offer
        roles = features._join(offer["job_role_names"])
        turn.fallback_answer = (
            f"I can set up a daily email alert for new {roles} jobs"
            + (f" in {place}" if place else "")
            + ". Press **Create alert** to confirm."
        )
        if not turn.owner_id:
            turn.fallback_answer += " You need to be logged in."

    def _draft_edit(self, turn, intent, state, history, limit) -> None:
        draft = dict(state.get("job_draft") or {})
        new, changed = features.apply_draft_edit(draft, turn.user_message)
        turn.action = "job_draft"
        turn.state = {**copy.deepcopy(state), "turn": turn.state.get("turn"), "job_draft": new}
        turn.response["job_draft"] = new
        if not changed:
            turn.fallback_answer = (
                'What should I change in the draft? For example "make it part time", '
                '"salary AED 4,000 - 5,000 per month", "add accommodation" or "location Doha".'
            )
        else:
            turn.fallback_answer = (
                f"Updated the draft ({'; '.join(changed)}). Open it in the Post Job form to review and publish."
            )
        turn.response["suggestions"] = job_draft.suggestions(new)

    def _reset(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        turn.state = empty_state()
        turn.fallback_answer = "Sure — starting a new search. What are you looking for?"

    def _smalltalk(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        turn.fallback_answer = answers.smalltalk_answer(intent.smalltalk)

    def _job_draft(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        """Draft a job post for review in the Post Job form. Writes nothing."""
        llm = self.llm if "job_draft" in settings.chat_llm_kinds else None
        draft, reason = job_draft.build_draft(turn.user_message, llm)
        turn.action = "job_draft"
        turn.response["job_draft"] = draft if draft.get("job_title") else None
        turn.response["llm"] = (
            {"used": True} if reason is None else {"used": False, "fallback_reason": reason}
        )
        turn.response["suggestions"] = job_draft.suggestions(draft)
        turn.fallback_answer = job_draft.answer_text(draft)
        # The search context is untouched: keep the previous state, plus the
        # draft so "make it part time" can edit it.
        turn.state = {
            **copy.deepcopy(state),
            "turn": turn.state.get("turn"),
            "job_draft": draft if draft.get("job_title") else state.get("job_draft"),
        }
        if not draft.get("job_title"):
            return
        duplicate = self._similar_own_job(turn.owner_id, draft)
        if duplicate:
            turn.response["duplicate_job"] = duplicate
            turn.fallback_answer += (
                f" Note: you already have an open \"{duplicate['title']}\" job"
                + (f" in {duplicate['place']}" if duplicate.get("place") else "")
                + ". You may want to renew or edit it from Manage jobs instead of posting it again."
            )
            turn.response["actions"] = [{"label": "Manage jobs", "url": "/dashboard/manage-jobs"}]
        matches = self._draft_candidates(draft)
        if matches:
            turn.response["related_results"] = matches
            turn.response["related_label"] = "Professionals who may fit this job"
            turn.fallback_answer += f" I also found {len(matches)} professionals on Hozpitality who may fit."

    def _similar_own_job(self, owner_id: str | None, draft: dict[str, str]) -> dict[str, Any] | None:
        """An open job of the member's company with the same title words."""
        if not owner_id:
            return None
        wanted = set(re.findall(r"[a-z]{3,}", (draft.get("job_title") or "").casefold()))
        if not wanted:
            return None
        for doc in self._repo.company_jobs(owner_id):
            title = str(doc.get("title") or nested(doc, "job", "title") or "")
            if wanted <= set(re.findall(r"[a-z]{3,}", title.casefold())):
                where = location_parts(doc)
                return {"title": title, "place": where.get("city") or where.get("country")}
        return None

    def _draft_candidates(self, draft: dict[str, str]) -> list[dict[str, Any]]:
        """Up to 3 professional profiles matching the drafted role (no contact details)."""
        place = draft.get("job_city") or draft.get("job_country")
        text = f"{draft['job_title']} professionals" + (f" in {place}" if place else " anywhere")
        try:
            plan = interpret(text, empty_state()).plan
            if plan is None or plan.entity != "professional":
                return []
            found = self.search.execute_plan(plan, original=text, limit=3, clarify=False)
        except Exception:
            return []
        return [r for r in (found.get("results") or []) if r.get("entity_type") == "professional"][:3]

    def _clarify_generic(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        turn.action = "clarify"
        turn.fallback_answer = (
            "What would you like me to search for? You can ask for jobs, professionals, companies, "
            'products, articles, events, awards or FAQs — for example "Find chef jobs in Dubai".'
        )

    def _clarification(
        self, state: dict[str, Any], intent: TurnIntent
    ) -> tuple[str | None, str | None]:
        """Return (question, pending field) when the merged state is under-specified."""
        entity = state.get("entity")
        filters = state.get("filters") or {}
        topic = bool(
            state.get("keywords")
            or filters.get("department")
            or filters.get("industry")
            or filters.get("category")
        )
        topic = (
            topic or bool(CONCEPT_FILTERS & set(filters)) or bool(state.get("related"))
        )
        if not has_search(state):
            return None, None
        if entity and not topic and not has_location(state):
            # "Find me a job" is too vague; "Find professionals in Dubai" is a
            # valid browse request and is searched directly.
            return TYPE_QUESTIONS.get(entity), "keywords"
        if (
            entity in LOCATION_REQUIRED
            and not has_location(state)
            and not state.get("location_any")
            and not state.get("location_asked")
            and state.get("entity_source") in {"text", "intent"}
        ):
            return LOCATION_QUESTION, "location"
        return None, None

    def _search(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        new_state = apply_intent(turn.state, intent)
        if intent.set_entity and intent.plan is not None:
            new_state["entity_source"] = intent.plan.entity_source or "text"
            new_state["location_asked"] = False
        turn.state = new_state

        if not has_search(new_state):
            self._clarify_generic(turn, intent, state, history, limit)
            return

        question, pending = self._clarification(new_state, intent)
        if question:
            turn.action = "clarify"
            new_state["pending"] = {"field": pending}
            if pending == "location":
                new_state["location_asked"] = True
                previous = (
                    (new_state.get("last_transition") or {}).get("previous") or {}
                ).get("location") or {}
                city = (
                    previous.get("city")
                    or previous.get("raw")
                    or previous.get("country")
                )
                turn.response["suggestions"] = [
                    s for s in (city, "Dubai", "Abu Dhabi", "Anywhere") if s
                ][:4]
                turn.response["suggestions"] = list(
                    dict.fromkeys(turn.response["suggestions"])
                )
            turn.fallback_answer = question
            turn.response["understanding"] = self._understanding(
                intent, new_state, {"clarification": question}
            )
            return

        plan = to_plan(new_state)
        result = self.search.execute_plan(
            plan, original=plan.original_query, limit=limit, clarify=False
        )
        self._present_search(turn, intent, result, more=False, history=history)

    def _more(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        if not has_search(state):
            turn.action = "more"
            turn.fallback_answer = (
                "Run a search first, then I can show you more results."
            )
            return
        plan = to_plan(turn.state)
        result = self.search.execute_plan(
            plan,
            original=plan.original_query,
            limit=limit,
            exclude_ids=list(turn.state.get("shown") or []),
            clarify=False,
        )
        self._present_search(turn, intent, result, more=True, history=history)

    def _present_search(
        self,
        turn: PreparedTurn,
        intent: TurnIntent,
        result: dict,
        *,
        more: bool,
        history,
    ) -> None:
        results = result.get("results") or []
        related = result.get("related_results") or []
        state = turn.state
        entries: list[dict[str, Any]] = []
        if results:
            entries = record_results(state, results, append=more)
        elif related:
            entries = record_results(state, related, related=True, append=more)
        elif not more:
            state["last_results"] = []
            state["current_list"] = []
        state["pending"] = None
        numbers = {entry["key"]: entry["position"] for entry in entries}
        for item in (*results, *related):
            item["number"] = numbers.get(
                f"{item.get('entity_type')}:{item.get('entity_id')}"
            )

        total_matches = int(result.get("total") or len(results))
        summary = answers.search_answer(
            state,
            results,
            related,
            total_matches=total_matches,
            more=more,
            corrected=result.get("corrected_query"),
        )
        location_fallback = (result.get("understanding") or {}).get("location_fallback")
        if location_fallback and not more and not results and related and result.get("message"):
            # Say exactly where these come from; never present them as
            # results in the requested city.
            summary = str(result["message"])
            if location_fallback.get("scope") == "country" and location_fallback.get("country"):
                summary += f" Here are results from elsewhere in {location_fallback['country']}."
        highlight = answers.search_highlight(state, results)
        turn.fallback_answer = f"{summary} {highlight}".strip()
        turn.fallback_suggestions = answers.search_suggestions(
            state,
            results or related,
            total_matches=total_matches,
            shown=len(state.get("shown") or []) or len(results),
        )
        turn.response.update(
            {
                "total": total_matches,
                "results": results,
                "related_results": related,
                "message": result.get("message"),
                "understanding": self._understanding(
                    intent, state, result.get("understanding") or {}
                ),
            }
        )
        shown = results or related
        turn.allowed_urls = {r["url"] for r in shown if r.get("url")}
        # Count validation must allow the authoritative total (e.g. 240) as
        # well as the visible result positions/counts (e.g. 5).
        turn.allowed_counts = set(range(0, max(len(results), len(related)) + 1))
        turn.allowed_counts.add(total_matches)
        if shown:
            turn.llm_kind = "more" if more else "search"
            turn.llm_messages = answers.build_messages(
                turn.llm_kind,
                user_message=turn.user_message,
                data=answers.search_llm_data(
                    public_state(state),
                    summary,
                    results,
                    related,
                    total_matches=total_matches,
                ),
                history=history,
            )
            turn.max_tokens = settings.ollama_max_answer_tokens

    def _entries_for_compare(
        self, state: dict[str, Any], intent: TurnIntent
    ) -> tuple[list[dict], str | None]:
        latest = numbered_list(state)
        if intent.ref_mode in {"ordinal", "last"} and intent.refs:
            entries = resolve_refs(state, intent)
            if entries:
                return entries, None
            # Asked for more records than the latest list holds.
            if (
                len(latest) >= 2
                and intent.ref_mode == "ordinal"
                and intent.refs == list(range(len(intent.refs)))
            ):
                return latest, (
                    f"The current list only has {len(latest)} results, so here is a comparison of those."
                )
            return [], None
        if intent.ref_mode in {"focus", "previous"}:
            return resolve_refs(state, intent), None
        return latest_page(state)[:5], None

    def _compare(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        entries, note = self._entries_for_compare(state, intent)
        requested = intent.requested_count or len(intent.refs) or 2
        if len(entries) < 2:
            count_word = {2: "two", 3: "three", 4: "four", 5: "five"}.get(
                requested, str(requested)
            )
            if not state.get("last_results"):
                turn.fallback_answer = f"I don't have {count_word} recent results to compare yet. Run a search first."
            else:
                turn.fallback_answer = (
                    f"I don't have {count_word} results in the current list to compare. "
                    'Try "compare the first two" or run a broader search.'
                )
            return

        docs = self.search.repository.fetch_by_ids(
            [e["doc_id"] for e in entries if e.get("doc_id")]
        )
        by_id = {str(d.get("_id")): d for d in docs}
        pairs = [(e, by_id[e["doc_id"]]) for e in entries if e.get("doc_id") in by_id]
        missing = len(entries) - len(pairs)
        if len(pairs) < 2:
            turn.fallback_answer = "Those records are no longer available, so I can't compare them. Try running the search again."
            return
        if missing:
            extra = f"{missing} of the requested records are no longer available."
            note = f"{note} {extra}" if note else extra

        entries_ok = [p[0] for p in pairs]
        docs_ok = [p[1] for p in pairs]
        comparison = answers.build_comparison(
            entries_ok, docs_ok, intent.compare_fields
        )
        results = [
            {
                **SearchService._result_payload(doc, 0.0, ["compared"]),
                "number": entry.get("position"),
            }
            for entry, doc in pairs
        ]
        turn.response.update(
            {"results": results, "comparison": comparison, "message": note}
        )
        turn.fallback_answer = answers.comparison_answer(
            comparison, intent.compare_fields, note
        )
        turn.allowed_urls = {r["url"] for r in results if r.get("url")}
        turn.allowed_counts = set(range(0, len(results) + 1))
        turn.llm_kind = "compare"
        turn.llm_messages = answers.build_messages(
            "compare",
            user_message=turn.user_message,
            data=answers.comparison_llm_data(comparison, intent.compare_fields),
            history=history,
        )
        turn.max_tokens = settings.ollama_max_compare_tokens

    def _detail(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        entries = resolve_refs(state, intent)
        if not entries:
            if intent.refs and intent.refs[0] >= 0:
                word = ORDINAL_WORDS.get(intent.refs[0] + 1, f"#{intent.refs[0] + 1}")
                available = len(numbered_list(state))
                turn.fallback_answer = (
                    f"I don't have a {word} result in the current list"
                    + (
                        f" (it has {available})."
                        if available
                        else ". Run a search first."
                    )
                )
            else:
                turn.fallback_answer = "I'm not sure which result you mean. Run a search first, then refer to a result by its number."
            return
        entry = entries[0]
        docs = (
            self.search.repository.fetch_by_ids([entry["doc_id"]])
            if entry.get("doc_id")
            else []
        )
        if not docs:
            turn.fallback_answer = (
                f"{entry.get('title') or 'That record'} is no longer available."
            )
            return
        doc = docs[0]
        detail = answers.detail_fields(doc, entry)
        set_focus(turn.state, entry["key"])
        result = {
            **SearchService._result_payload(doc, 0.0, ["referenced"]),
            "number": entry.get("position"),
        }
        results = [result]
        company_profile = None
        low = turn.user_message.casefold()
        if (
            intent.question_field == "company"
            and doc.get("entity_type") != "company"
            and detail.get("company")
            and re.search(r"\b(?:tell|about|profile|more|details?|show|who)\b", low)
        ):
            profiles = self.search.repository.find_by_titles(
                "company", [detail["company"]], limit=1
            )
            if profiles:
                company_profile = SearchService._result_payload(
                    profiles[0], 0.0, ["company_profile"]
                )
                results.append(company_profile)

        turn.response.update({"results": results, "detail": detail})
        answer = answers.detail_answer(detail, intent.question_field, intent.open_link)
        if intent.question_field == "company" and detail.get("company"):
            answer += " I found their company profile below." if company_profile else ""
        turn.fallback_answer = answer
        turn.allowed_urls = {r["url"] for r in results if r.get("url")}
        turn.allowed_counts = {0, 1}
        # Field questions and "open" are answered exactly and instantly; the
        # LLM only summarizes a record when the user asked for more about it.
        if (
            intent.question_field is None
            and not intent.open_link
            and detail.get("description")
        ):
            turn.llm_kind = "detail"
            turn.llm_messages = answers.build_messages(
                "detail",
                user_message=turn.user_message,
                data=answers.detail_llm_data(detail, intent.question_field),
                history=history,
            )
            turn.max_tokens = settings.ollama_max_answer_tokens

    def _related_entity(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        entries = (
            resolve_refs(state, intent)
            if intent.ref_mode not in {None, "all"}
            else resolve_refs(state, TurnIntent(ref_mode="all"))
        )
        docs = self.search.repository.fetch_by_ids(
            [e["doc_id"] for e in entries if e.get("doc_id")]
        )
        names: list[str] = []
        for doc in docs:
            name = company_name(doc)
            if name and name not in names:
                names.append(name)
        if not names:
            turn.fallback_answer = "The latest results don't include company information, so I can't tell which companies are behind them."
            return
        profiles = self.search.repository.find_by_titles("company", names, limit=limit)
        results = [
            SearchService._result_payload(p, 0.0, ["company_profile"]) for p in profiles
        ]
        listed = ", ".join(names[:5])
        if results:
            for entry, item in zip(
                record_results(turn.state, results, mark_shown=False), results
            ):
                item["number"] = entry["position"]
            answer = (
                f"The latest results are from {listed}. "
                f"I found {len(results)} matching company profile{'s' if len(results) != 1 else ''}."
            )
        else:
            answer = f"The latest results are from {listed}. I couldn't find company profiles for them."
        turn.response.update({"results": results})
        turn.fallback_answer = answer

    def _faq(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        """Information question: answered only from FAQ records in MongoDB."""
        plan = intent.plan
        new_state = empty_state()
        for key in (
            "result_history",
            "current_list",
            "last_results",
            "focus",
            "previous_focus",
            "turn",
        ):
            new_state[key] = copy.deepcopy(turn.state.get(key))
        new_state.update(
            {
                "entity": "faq",
                "entity_source": "faq",
                "keywords": list(plan.keywords if plan else []),
            }
        )
        new_state["last_transition"] = {
            "transition": "faq",
            "reason": intent.transition_reason,
            "is_new_search": True,
            "is_context_continuation": False,
            "inherited": [],
            "discarded": [
                k
                for k in ("entity", "keywords", "location", "filters")
                if _present(state.get(k))
            ],
            "previous": {
                "entity": state.get("entity"),
                "keywords": state.get("keywords") or [],
            },
        }
        new_state["topic"] = None
        turn.state = new_state
        result = self.search.execute_plan(
            to_plan(new_state),
            original=plan.original_query if plan else "",
            limit=limit,
            clarify=False,
        )
        results = result.get("results") or []
        related = result.get("related_results") or []
        entries = record_results(new_state, results or related, related=not results)
        numbers = {entry["key"]: entry["position"] for entry in entries}
        for item in (*results, *related):
            item["number"] = numbers.get(
                f"{item.get('entity_type')}:{item.get('entity_id')}"
            )
        if results:
            # FAQ responses are answer-only. The UI should not turn an information
            # question into a list of FAQ links/cards or append a secondary FAQ CTA.
            top = results[0]
            answer = (top["metadata"].get("answer") or top.get("description") or "").strip()
            turn.fallback_answer = answer
            turn.fallback_suggestions = answers.faq_suggestions(results)
        else:
            # A question can be useful even when no FAQ record matches exactly.
            # Fall back to deterministic platform guidance rather than inventing
            # database facts or exposing loosely related FAQ records.
            guidance = answers.generic_guidance_answer(turn.user_message)
            if guidance:
                turn.fallback_answer = guidance
            elif related:
                turn.fallback_answer = (
                    "I couldn't find an exact FAQ answer for that. "
                    "If you tell me what you want to do on Hozpitality, I can guide you from the available platform information."
                )
            else:
                turn.fallback_answer = (
                    "I couldn't find an answer to that in the Hozpitality information available to me. "
                    "Try rephrasing the question or tell me what you want to do on the platform."
                )
        turn.response.update(
            {
                "results": results,
                "related_results": related,
                "understanding": self._understanding(
                    intent, new_state, result.get("understanding") or {}
                ),
            }
        )
        # Let the LLM decide whether a long FAQ/information answer is best
        # presented as a paragraph, bullets, or named sections. The underlying
        # FAQ answer remains the deterministic fallback and grounding source.
        if results:
            turn.allowed_urls = {
                r["url"] for r in results if r.get("url")
            }
            turn.allowed_counts = set(range(0, len(results) + 1))
            turn.llm_kind = "faq"
            turn.llm_messages = answers.build_messages(
                "faq",
                user_message=turn.user_message,
                data=answers.search_llm_data(
                    public_state(new_state),
                    turn.fallback_answer,
                    results,
                    related,
                ),
                history=history,
            )
            turn.max_tokens = settings.ollama_max_answer_tokens

    def _facet(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        """List a concept stored inside documents (e.g. supplier categories)."""
        plan = intent.plan
        new_state = apply_intent(
            turn.state,
            TurnIntent(
                action="search",
                transition="new_search",
                transition_reason=intent.transition_reason,
                set_entity=plan.entity if plan else None,
                set_filters={
                    k: v
                    for k, v in (plan.filters if plan else {}).items()
                    if k in CONCEPT_FILTERS
                },
                set_location=(
                    {"city": plan.city, "country": plan.country, "raw": None}
                    if plan and (plan.city or plan.country)
                    else None
                ),
                plan=plan,
            ),
        )
        new_state["entity_source"] = "concept"
        turn.state = new_state
        result = (
            self.search.execute_plan(plan, original=plan.original_query, clarify=False)
            if plan
            else {}
        )
        values = result.get("facets") or []
        from .schema_map import FACET_LABELS

        label = FACET_LABELS.get(plan.facet if plan else "", "values")
        if values:
            listed = ", ".join(f"{v['name']} ({v['count']})" for v in values[:15])
            turn.fallback_answer = f"These are the {label} on Hozpitality: {listed}."
            if plan and plan.facet == "supplier_category":
                turn.response["suggestions"] = [
                    f"Find suppliers in supplier category {v['name']}"
                    for v in values[:3]
                ]
        else:
            turn.fallback_answer = (
                f"I couldn't find any {label} in the Hozpitality data."
            )
        turn.response.update(
            {
                "facets": values,
                "understanding": self._understanding(
                    intent, new_state, result.get("understanding") or {}
                ),
            }
        )

    @staticmethod
    def _understanding(
        intent: TurnIntent, state: dict[str, Any], extra: dict[str, Any]
    ) -> dict[str, Any]:
        """Debuggable account of the turn: entity choice, transition, filters."""
        plan = intent.plan
        context = dict(state.get("last_transition") or {})
        context.pop("previous", None)
        return {
            **extra,
            "turn": intent.as_dict(),
            "entity": state.get("entity"),
            "entity_reason": plan.entity_reason if plan else None,
            "is_faq": intent.action == "faq",
            "is_new_search": bool(context.get("is_new_search")),
            "is_context_continuation": bool(context.get("is_context_continuation")),
            "context": context,
        }

    # ------------------------------------------------------------------
    # Presentation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _references(state: dict[str, Any]) -> list[dict[str, Any]]:
        refs = []
        for key in state.get("last_results") or []:
            entry = history_lookup(state, key)
            if entry:
                refs.append(
                    {
                        "number": entry.get("position"),
                        "key": key,
                        "entity_type": entry.get("entity_type"),
                        "entity_id": entry.get("entity_id"),
                        "title": entry.get("title"),
                        "url": entry.get("url"),
                        "related": entry.get("related", False),
                    }
                )
        return refs

    @staticmethod
    def _suggestions(turn: PreparedTurn) -> list[str]:
        """Only provide deterministic suggestions when the user must choose a clarification.

        Search/detail/FAQ suggestions are generated by the grounded LLM from the
        current answer. Generic profile/entity suggestions are intentionally not
        used because they can be unrelated to what the user just asked.
        """
        if turn.action == "clarify":
            pending = (turn.state.get("pending") or {}).get("field")
            if pending == "location":
                return ["Dubai", "Abu Dhabi", "Anywhere"]
        return []


__all__ = ["ChatService", "PreparedTurn", "ENTITY_LABELS", "entity_label"]
