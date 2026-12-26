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
from functools import partial
from typing import Any
from uuid import uuid4

from . import answers, compare, features, filters as filter_rules, job_draft, paging, parallel, phrases, presentation
from .config import settings
from .conversation import ConversationRepository
from .dialogue import (
    ENTITY_LABELS,
    REFINEMENT_LEAD,
    RESTRICTIVE,
    SEARCH_VERB,
    TurnIntent,
    at_company,
    entity_label,
    interpret,
    parse_refs,
    singular,
)
from .evidence import all_texts, company_name, first_text, location_parts, nested
from .location import visitor_place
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
    MODULES,
    SEARCH_FIELDS,
    apply_intent,
    change_filters,
    change_scope,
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
    restore_search,
    set_focus,
    snapshot_search,
    switch_module,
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
MODULE_PREVIEW = 3  # records per module when all modules are searched

# Structured requests from the interface. They change or continue the current
# search from its stored state; their button text is never searched.
OPERATIONS = {
    "more", "set_module", "set_filters", "clear_filters", "set_scope", "set_sort",
    "repeat", "run_saved", "compare",
}


class SearchExpired(Exception):
    """The result list a request refers to is no longer kept."""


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
    # Structured request fields (operation, module, filters, cursor, ...).
    options: dict[str, Any] = field(default_factory=dict)
    # The client sends structured fields, so it can show scope and filter
    # choices and does not need to be asked for a location first.
    interactive: bool = False
    silent: bool = False
    near: dict[str, Any] | None = None
    history_key: str | None = None
    record_query: str | None = None
    message_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=time.perf_counter)


class ChatService:
    """Conversational orchestration over the Phase 2 search service."""

    def __init__(
        self,
        search_service: SearchService,
        conversations: ConversationRepository,
        llm: OllamaChatClient | None = None,
        user_data: Any = None,
        tracker: Any = None,
    ):
        self.user_data = user_data
        self.tracker = tracker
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
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if valid_conversation_id(conversation_id):
            # Serialize turns of one conversation within this worker; the
            # versioned write in finalize() protects across workers.
            with self.conversations.lock(str(conversation_id)):
                return self._chat_once(message, conversation_id, limit, owner_id, options)
        return self._chat_once(message, conversation_id, limit, owner_id, options)

    def _chat_once(
        self,
        message: str,
        conversation_id: str | None,
        limit: int,
        owner_id: str | None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        turn = self.prepare(
            message=message,
            conversation_id=conversation_id,
            limit=limit,
            owner_id=owner_id,
            options=options,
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
        options: dict[str, Any] | None = None,
    ) -> PreparedTurn:
        ensure_timings()
        options = {k: v for k, v in (options or {}).items() if v is not None}
        operation = options.get("operation")
        if operation not in OPERATIONS:
            operation = None
        message = " ".join((message or "").strip().split())[
            : settings.chat_max_message_chars
        ]
        conversation = self.conversations.ensure(conversation_id, owner_id=owner_id)
        cid = conversation["conversation_id"]
        set_conversation_id(cid)
        state = normalize_state(conversation.get("state"))
        history = conversation.get("messages") or []
        version = conversation.get("version")
        limit = min(
            max(int(limit), 1),
            settings.chat_page_size_max if options else settings.max_results,
        )

        original_message = message
        translated = None
        language = None if operation else features.script_language(message)
        if language:
            translated = self._translate(message)
            if translated:
                message = translated

        if operation:
            intent = TurnIntent(action=operation, transition="continuation")
        else:
            intent = interpret(message, state)
        feature = (
            None
            if operation or (language and not translated)
            else self._feature_route(message, state)
        )
        at = None if operation else self._at_company(message, state)
        if at:
            intent, feature = at, None
        if operation or at:
            pass
        elif language and not translated:
            intent.action = "language"
        elif feature:
            intent.action = feature
        elif job_draft.is_job_request(message):
            intent.action = "job_draft"
        elif compare.edit_in(message) or (
            compare.asks_which(message)
            and ((state.get("comparison") or {}).get("active") or len(state.get("last_results") or []) > 1)
        ):
            intent.action = "compare"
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
            "repeat": self._structured,
            "set_module": self._structured,
            "set_filters": self._structured,
            "clear_filters": self._structured,
            "set_scope": self._structured,
            "set_sort": self._structured,
            "run_saved": self._structured,
            "similar": self._similar,
            "compare": self._compare,
            "detail": self._detail,
            "related_entity": self._related_entity,
            "faq": self._faq,
            "facet": self._facet,
            "job_draft": self._job_draft,
        }.get(intent.action, self._search)

        new_state = copy.deepcopy(state)
        new_state["turn"] = int(new_state.get("turn") or 0) + 1
        snapshot_search(new_state)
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
            options=options,
            interactive=bool(options),
            silent=bool(operation),
            history_key=options.get("history_key"),
        )
        if turn.interactive and intent.action != "more":
            turn.near = visitor_place(self._repo, owner_id, options.get("context"))
        handler(turn, intent, state, history, limit)
        if not operation:
            self._attach_howto(turn, message)
            if turn.action in {"faq", "insight", "my_jobs"} or (
                turn.action == "search"
                and (turn.state.get("last_transition") or {}).get("is_new_search")
            ):
                turn.record_query = original_message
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
        turn.response["message_id"] = turn.message_id
        turn.response["intent"] = presentation.turn_intent(
            turn.action,
            (turn.state.get("last_transition") or {}).get("transition"),
            bool(turn.response.get("actions")),
        )
        turn.response["module"] = turn.state.get("module") or turn.state.get("entity")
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
            message_id=turn.message_id,
            silent=turn.silent,
            owner_id=turn.owner_id,
        )
        if turn.record_query and turn.history_key and self.user_data is not None:
            try:
                self.user_data.record(
                    turn.history_key, turn.record_query, turn.response.get("module")
                )
            except Exception as exc:
                # History is a convenience: never fail an answered question.
                log_event("history_write_failed", level=logging.WARNING, error=type(exc).__name__)
        if self.tracker is not None:
            try:
                self.tracker.turn(turn)
            except Exception as exc:
                log_event("analytics_failed", level=logging.WARNING, error=type(exc).__name__)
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
        if self._can_browse(state):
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

    @staticmethod
    def _can_browse(state: dict[str, Any]) -> bool:
        """Clients that show filters and scope choices get results first.

        Asking for a place or a job type is only necessary when there is
        neither a topic nor any place to start from.
        """
        if not state.get("interactive"):
            return False
        filters = state.get("filters") or {}
        return bool(
            state.get("keywords")
            or filters
            or state.get("near")
            or state.get("sort")
            or state.get("related")
            or state.get("entity") not in LOCATION_REQUIRED
        )

    @staticmethod
    def _new_topic(turn: PreparedTurn, intent: TurnIntent) -> None:
        """Do not mix the topic of the previous search into a new one.

        "Find executive chefs" after "hotel jobs" is a new request. A bare
        "Marriott" keeps the module and the place, but no longer "hotel".
        """
        plan = intent.plan
        if intent.transition != "modification" or intent.set_keywords is None or plan is None:
            return
        state = turn.state
        message = turn.user_message.strip().casefold()
        if REFINEMENT_LEAD.match(message) or RESTRICTIVE.search(message):
            return
        complete = bool(SEARCH_VERB.match(message))
        people = plan.entity == "professional" and state.get("entity") not in {
            "job", "professional", None,
        }
        if complete or people:
            intent.transition = "new_search"
            intent.transition_reason = "complete new request"
            intent.set_entity = plan.entity
            return
        strict = set(state.get("strict_filters") or [])
        for key in ("level", "department", "industry", "category"):
            if (
                key in (state.get("filters") or {})
                and key not in strict
                and key not in intent.set_filters
                and key not in intent.remove_filters
            ):
                intent.remove_filters.append(key)

    def _choose_module(
        self, turn: PreparedTurn, intent: TurnIntent, state: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply the selected module chip to a new request.

        A module named in the message ("chef jobs") wins over the chip; a
        module only guessed from a role word does not.
        """
        chip = turn.options.get("module")
        plan = intent.plan
        if not chip or intent.transition != "new_search" or state.get("related"):
            return state
        named = bool(plan) and (
            plan.entity_source in {"text", "intent", "faq"}
            or CONCEPT_FILTERS & set(plan.filters or {})
        )
        if chip == "all":
            if state.get("entity") is None and has_search(state):
                state["module"] = "all"
            return state
        if named or state.get("entity") == chip:
            return state
        transition = state.get("last_transition")
        chosen = switch_module(state, chip)
        chosen["module_base"] = None
        chosen["last_transition"] = transition
        return chosen

    def _search(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        if turn.interactive:
            self._new_topic(turn, intent)
            if state.get("entity") == "job" and intent.transition == "modification":
                # A refinement is a requirement, like the experience button.
                intent.strict_filters += [
                    k for k in ("experience", "experience_max")
                    if k in intent.set_filters and k not in intent.strict_filters
                ]
        new_state = apply_intent(turn.state, intent)
        if turn.interactive and intent.add_keywords:
            # "luxury hotel executive chef": what was added describes the rest.
            new_state["keywords"] = list(
                dict.fromkeys([*intent.add_keywords, *(new_state.get("keywords") or [])])
            )[:12]
        if turn.interactive and intent.transition in {"new_search", "modification"}:
            source = intent.plan.entity_source if intent.plan else None
            phrases.keep_title(
                new_state, message=turn.user_message,
                weak_entity=intent.transition == "new_search" and source not in {"text", "intent"},
            )
        new_state = self._choose_module(turn, intent, new_state)
        new_state["near"] = turn.near
        new_state["interactive"] = turn.interactive
        if intent.transition == "new_search" or not new_state.get("original_query"):
            new_state["original_query"] = turn.user_message
        if intent.set_entity and intent.plan is not None:
            new_state["entity_source"] = intent.plan.entity_source or "text"
            new_state["location_asked"] = False
        turn.state = new_state

        if intent.conflict:
            # The consistent part of the request is kept; the answer completes it.
            place = "location" in intent.conflict["keys"]
            new_state["pending"] = {"field": "location"} if place else None
            self._ask_conflict(turn, intent.conflict)
            return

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

        result = self._first_page(new_state, limit)
        self._present_search(turn, intent, result, more=False, history=history)

    # ------------------------------------------------------------------
    # Result lists: first page, next pages, structured changes
    # ------------------------------------------------------------------

    @staticmethod
    def _preference(state: dict[str, Any]) -> dict[str, Any] | None:
        if has_location(state):
            location = state.get("location") or {}
            if location.get("city") and location.get("country"):
                # Only counted, never mixed into the city's results.
                return {"wider": location["country"]}
            return None
        if state.get("location_any"):
            return None
        return state.get("near")

    def _first_page(self, state: dict[str, Any], limit: int) -> dict[str, Any]:
        """Run the current search from its beginning and give it an identity."""
        preference = self._preference(state)
        if state.get("comparison"):
            # Kept for "add ... to the comparison", but "which one" now means
            # the new list.
            state["comparison"]["active"] = False
        state["shown"] = []
        state["search_id"] = paging.search_id(state, preference)
        if state.get("module") == "all":
            result = self._all_modules(state, preference)
        else:
            plan = to_plan(state)
            result = self.search.execute_page(
                plan,
                original=plan.original_query,
                limit=limit,
                exclude_ids=list(state.get("exclude") or []),
                preference=preference,
                sort=state.get("sort"),
            )
        state["totals"] = {
            "total": int(result.get("total") or 0),
            "minimum": bool(result.get("total_is_minimum")),
            "partial": bool(result.get("partial_only")),
            "counts": result.get("location_counts"),
        }
        return result

    def _next_page(self, state: dict[str, Any], limit: int, *, fallback: bool) -> dict[str, Any]:
        """Records after everything already delivered, never repeating one."""
        shown = list(state.get("shown") or [])
        if state.get("module") == "all" or len(shown) >= settings.chat_max_shown:
            return {"results": [], "related_results": [], "has_more": False}
        plan = to_plan(state)
        return self.search.execute_page(
            plan,
            original=plan.original_query,
            limit=min(limit, settings.chat_max_shown - len(shown)),
            exclude_ids=[*(state.get("exclude") or []), *shown],
            preference=self._preference(state),
            sort=state.get("sort"),
            counts=not state.get("totals"),
            fallback=fallback,
        )

    def _all_modules(
        self, state: dict[str, Any], preference: dict[str, Any] | None
    ) -> dict[str, Any]:
        """The best records of every module for one request."""
        groups: list[dict[str, Any]] = []
        understanding: dict[str, Any] = {}

        def run(module: str) -> dict[str, Any]:
            part = switch_module({**state, "module_base": None}, module)
            plan = to_plan(part)
            return self.search.execute_page(
                plan, original=plan.original_query, limit=MODULE_PREVIEW,
                preference=preference, sort=part.get("sort"), fallback=False,
            )

        pages = parallel.modules([partial(run, module) for module in MODULES])
        for module, found in zip(MODULES, pages):
            understanding = found.get("understanding") or understanding
            if found.get("results"):
                groups.append(
                    {
                        "module": module,
                        "label": presentation.MODULE_LABELS[module],
                        "total": int(found.get("total") or 0),
                        "total_is_minimum": bool(found.get("total_is_minimum")),
                        "partial": bool(found.get("partial_only")),
                        "results": found["results"],
                    }
                )
        # Modules that only match part of the request are noise next to
        # modules that match all of it.
        complete = [g for g in groups if not g["partial"]]
        partial_only = bool(groups) and not complete
        groups = complete or groups
        rank = {"exact": 0, "high": 1, None: 1, "related": 2}
        groups.sort(key=lambda g: rank.get(g["results"][0].get("relevance"), 2))
        return {
            "results": [r for g in groups for r in g["results"]],
            "related_results": [],
            "groups": groups,
            "total": sum(g["total"] for g in groups),
            "partial_only": partial_only,
            "understanding": {**understanding, "entity": None},
            "has_more": False,
        }

    def _structured(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        """Chips, quick replies, scope and sort: change the stored search."""
        options, operation = turn.options, intent.action
        current = turn.state
        if options.get("search_id") and not restore_search(current, str(options["search_id"])):
            raise SearchExpired()
        if operation == "run_saved":
            saved = (
                self.user_data.get_saved(turn.history_key, str(options.get("saved_id") or ""))
                if self.user_data is not None and turn.owner_id
                else None
            )
            if not saved:
                raise SearchExpired()
            stored = saved.get("search") or {}
            fresh = empty_state()
            for key in SEARCH_FIELDS:
                value = stored.get(key)
                current[key] = copy.deepcopy(value if value is not None else fresh.get(key))
        elif operation == "set_module":
            current = switch_module(current, str(options.get("module") or "all"))
        elif operation in {"set_filters", "clear_filters"}:
            clash = filter_rules.range_conflict(options.get("filters") or {})
            if clash:
                self._ask_conflict(turn, clash)
                return
            wanted = {
                k: v
                for k, v in (options.get("filters") or {}).items()
                if self._filter_allowed(current.get("entity"), k)
            }
            current = change_filters(
                current,
                set_filters=wanted,
                remove=options.get("remove_filters") or [],
                clear=operation == "clear_filters",
            )
            place = options.get("location") or {}
            if place.get("city") or place.get("country"):
                current = change_scope(
                    current, "city" if place.get("city") else "country",
                    place.get("city"), place.get("country"),
                )
        elif operation == "set_scope":
            place = options.get("location") or {}
            current = change_scope(
                current, str(options.get("scope") or "worldwide"),
                place.get("city"), place.get("country"),
            )
        elif operation == "set_sort":
            sort = options.get("sort")
            current["sort"] = None if sort in {None, "relevance"} else sort
        turn.state = current
        current["interactive"] = True
        current["near"] = turn.near
        turn.action = "search"
        if not has_search(current) and current.get("module") != "all":
            self._clarify_generic(turn, intent, state, history, limit)
            return
        if current.get("module") == "all" and not (
            current.get("keywords") or has_location(current)
        ):
            turn.action = "clarify"
            turn.fallback_answer = "What would you like to find across all of Hozpitality?"
            return
        question, pending = self._clarification(current, intent)
        if question:
            turn.action = "clarify"
            current["pending"] = {"field": pending}
            turn.fallback_answer = question
            return
        result = self._first_page(current, limit)
        self._present_search(turn, intent, result, more=False, history=history)
        if operation == "run_saved":
            totals = current.get("totals") or {}
            self.user_data.note_run(
                turn.history_key, str(options["saved_id"]),
                0 if totals.get("partial") else int(totals.get("total") or 0),
            )

    @staticmethod
    def _ask_conflict(turn: PreparedTurn, clash: dict[str, Any]) -> None:
        """Contradictory requirements are asked about, never guessed."""
        turn.action = "clarify"
        turn.fallback_answer = str(clash["question"])
        turn.response["suggestions"] = list(clash["options"])

    @staticmethod
    def _filter_allowed(entity: str | None, key: str) -> bool:
        from .schema_map import filter_applies

        return bool(entity) and filter_applies(entity, key)

    def _similar(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        """Records that share the stored role, industry or category of one."""
        entries = resolve_refs(state, intent)[:1]
        docs = (
            self._repo.fetch_by_ids([entries[0]["doc_id"]])
            if entries and entries[0].get("doc_id")
            else []
        )
        if not docs:
            turn.action = "clarify"
            turn.fallback_answer = (
                'Similar to which one? Say for example "similar to the first one".'
            )
            return
        doc = docs[0]
        entity = str(doc.get("entity_type"))
        new = {**turn.state}
        for key in SEARCH_FIELDS:
            new[key] = copy.deepcopy(empty_state().get(key))
        filters: dict[str, Any] = {}
        words: list[str] = []
        basis: list[str] = []
        if entity == "company":
            basis = [
                n for n in all_texts(doc, "company.industries.name") if n.casefold() != "supplier"
            ][:1]
            if basis:
                filters["industry"] = basis[0]
        elif entity in {"product", "article"}:
            path = "categories.name" if entity == "product" else "category.name"
            basis = all_texts(doc, path)[:1]
            if basis:
                filters["category"] = basis[0]
        elif entity in {"job", "professional"}:
            path = "job.roles.name" if entity == "job" else "professional.job_role.name"
            basis = all_texts(doc, path)[:1]
            words = [w for w in re.findall(r"[a-z]{2,}", basis[0].casefold())] if basis else []
        elif entity == "event":
            place = location_parts(doc).get("country")
            basis = [f"events in {place}"] if place else []
            if place:
                new["location"] = {"city": None, "country": place, "raw": None}
        if not basis:
            turn.action = "clarify"
            turn.fallback_answer = (
                "That record has no category or role to compare with, so I can't pick similar ones."
            )
            return
        key = f"{entity}:{entries[0].get('entity_id')}"
        new.update(
            {
                "entity": entity,
                "entity_source": "similar",
                "keywords": words,
                "filters": filters,
                "strict_filters": list(filters),
                "exclude": [key, str(doc.get("_id"))],
                "near": turn.near,
                "interactive": turn.interactive,
                "original_query": turn.user_message,
            }
        )
        previous = state.get("location") or {}
        if entity != "event" and any(previous.values()):
            new["location"] = copy.deepcopy(previous)
        turn.state = new
        result = self._first_page(new, limit)
        self._present_search(turn, intent, result, more=False, history=history)
        turn.action = "similar"
        title = presentation.clean_untrusted_text(doc.get("title"), 80)
        if result.get("results"):
            shared = "role" if words else "industry" if entity == "company" else "category"
            where = answers.location_text(new)
            turn.fallback_answer = (
                f"Similar to {title}: {int(result.get('total') or 0):,} other "
                f"{entity_label(entity, 2)}"
                + (f" in {where}." if entity == "event" else f" with the same {shared} ({basis[0]})"
                   + (f" in {where}." if where else "."))
            )
        else:
            turn.fallback_answer = f"I couldn't find other {entity_label(entity, 2)} like {title}."

    def _more(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        if not has_search(state):
            turn.action = "more"
            turn.fallback_answer = (
                "Run a search first, then I can show you more results."
            )
            return
        cursor = turn.options.get("cursor")
        if cursor:
            search_id, offset = paging.decode(str(cursor))
            if not restore_search(turn.state, search_id):
                raise SearchExpired()
            shown = list(turn.state.get("shown") or [])
            if offset > len(shown):
                raise paging.InvalidCursor("cursor is ahead of the list")
            if offset < len(shown):
                self._replay_page(turn, intent, shown, offset, limit)
                return
        if not turn.state.get("search_id"):
            # Conversation stored before result lists had an identity.
            turn.state["search_id"] = paging.search_id(
                turn.state, self._preference(turn.state)
            )
        result = self._next_page(turn.state, limit, fallback=not turn.silent)
        self._present_search(turn, intent, result, more=True, history=history)

    def _replay_page(
        self, turn: PreparedTurn, intent: TurnIntent, shown: list[str], offset: int, limit: int
    ) -> None:
        """The same page again after a lost response (nothing is skipped)."""
        keys = shown[offset : offset + limit]
        plan = to_plan(turn.state)
        docs = self._repo.fetch_by_ids(
            [(history_lookup(turn.state, k) or {}).get("doc_id") or k for k in keys]
        )
        results = self.search.payloads_for(docs, plan)
        for item in results:
            key = f"{item['entity_type']}:{item['entity_id']}"
            item["number"] = shown.index(key) + 1 if key in shown else None
        end = offset + len(keys)
        totals = turn.state.get("totals") or {}
        turn.response.update({"results": results, "total": int(totals.get("total") or 0)})
        turn.fallback_answer = f"Showing results {offset + 1} to {end}."
        self._describe_list(
            turn,
            results,
            more=True,
            has_more=end < len(shown) or bool(turn.state.get("more_available")),
            offset=end,
        )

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
        totals = state.get("totals") or {}
        self._add_open_jobs(results)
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

        total_matches = int((totals.get("total") if more else 0) or result.get("total") or len(results))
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
        if turn.interactive or totals.get("partial"):
            summary = self._list_summary(state, result, summary, total_matches, more=more)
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
        self._describe_list(
            turn, results or related, more=more, has_more=bool(result.get("has_more")),
            groups=result.get("groups"),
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

    def _add_open_jobs(self, results: list[dict[str, Any]]) -> None:
        companies = [r for r in results if r.get("entity_type") == "company"]
        count_jobs = getattr(self.search.repository, "open_job_counts", None)
        if not companies or not callable(count_jobs):
            return
        counts = count_jobs([r.get("entity_id") for r in companies])
        for item in companies:
            count = counts.get(str(item.get("entity_id")))
            if count:
                item["metadata"]["open_jobs"] = count

    @staticmethod
    def _list_summary(
        state: dict[str, Any], result: dict[str, Any], default: str, total: int, *, more: bool
    ) -> str:
        """One honest sentence about the list, from real counts."""
        results = result.get("results") or []
        corrected = result.get("corrected_query")
        prefix = f'(Searching for "{corrected}".) ' if corrected and not more else ""
        if not results:
            return default
        if state.get("module") == "all":
            parts = [
                f"{g['total']:,} {entity_label(g['module'], g['total'])}"
                for g in result.get("groups") or []
            ]
            listed = ", ".join(parts[:-1]) + f" and {parts[-1]}" if len(parts) > 1 else parts[0]
            words = answers.show_words(state.get("keywords") or [])
            if result.get("partial_only"):
                return f"{prefix}Nothing matches all of “{words}”. The closest results are below."
            return f"{prefix}“{words}” matches {listed}."
        totals = state.get("totals") or {}
        if more:
            return f"Here {'is' if len(results) == 1 else 'are'} {len(results)} more."
        if totals.get("partial"):
            place = answers.location_text(state)
            wanted = answers.describe_search({**state, "filters": {}}, 2)
            return (
                f"{prefix}No record matches every part of “{wanted}”. "
                f"These are the closest matches{f' in {place}' if place else ''}."
            )
        counts = totals.get("counts") or {}
        if not has_location(state):
            near = presentation.near_answer(state, counts, state.get("sort"))
            if near:
                return prefix + near
        at_least = "at least " if totals.get("minimum") else ""
        text = f"{prefix}I found {at_least}{total:,} {answers.describe_search(state, total)}."
        wider = int(counts.get("country") or 0) - total
        if wider > 0:
            place = presentation.the_country(str((state.get("location") or {}).get("country")))
            text += f" There {'is' if wider == 1 else 'are'} {wider:,} more across {place}."
        return text

    def _describe_list(
        self,
        turn: PreparedTurn,
        results: list[dict[str, Any]],
        *,
        more: bool,
        has_more: bool,
        offset: int | None = None,
        groups: list[dict[str, Any]] | None = None,
    ) -> None:
        """Pagination, filters, scope and sources for the client."""
        state = turn.state
        totals = state.get("totals") or {}
        shown = len(state.get("shown") or [])
        if offset is None:
            offset = shown
            has_more = has_more and shown < settings.chat_max_shown
            state["more_available"] = has_more
        search_id = state.get("search_id")
        exact = bool(turn.response.get("results"))
        turn.response["pagination"] = {
            "has_more": has_more,
            "next_cursor": paging.encode(search_id, offset) if has_more and search_id else None,
            "shown": offset,
            "total": int(totals.get("total") or 0),
            "total_is_minimum": bool(totals.get("minimum")),
            "limit_reached": shown >= settings.chat_max_shown,
        }
        turn.response["search_id"] = search_id
        if more:
            return
        preference = self._preference(state)
        location = state.get("location") or {}
        explicit = has_location(state)
        turn.response["location_context"] = {
            "city": location.get("city") if explicit else (preference or {}).get("city"),
            "country": location.get("country") if explicit else (preference or {}).get("country"),
            "source": "explicit" if explicit else (preference or {}).get("source") or "none",
            "counts": totals.get("counts"),
        }
        turn.response["understood_query"] = presentation.understood(state)
        turn.response["original_query"] = state.get("original_query")
        turn.response["applied_filters"] = presentation.applied_filters(state)
        turn.response["sort"] = state.get("sort") or "relevance"
        if not turn.interactive:
            return
        turn.response["filter_options"] = presentation.filter_options(self._repo, state)
        turn.response["sort_options"] = (
            presentation.sort_options(state) if state.get("entity") else []
        )
        if groups is not None:
            turn.response["groups"] = groups
        actions = (
            presentation.scope_actions(state, totals.get("counts"))
            if exact
            else presentation.empty_actions(state)
        )
        if exact and totals.get("partial"):
            actions += [
                a for a in presentation.empty_actions(state) if a["operation"] != "set_scope"
            ]
        turn.response["suggested_actions"] = actions
        turn.response["quick_filters"] = (
            presentation.quick_filters(state, results) if exact else []
        )
        questions = presentation.suggested_questions(state, results if exact else [])
        if not exact:
            questions += self._related_titles(state)
        turn.response["suggested_questions"] = questions[:4]
        by_module: dict[str, list[str]] = {}
        for item in results:
            by_module.setdefault(str(item["entity_type"]), []).append(str(item.get("doc_id") or ""))
        module_totals = (
            {g["module"]: g["total"] for g in groups}
            if groups
            else {str(state.get("entity")): int(totals.get("total") or 0)}
        )
        newest = {}
        for module, ids in by_module.items():
            try:
                newest[module] = self._repo.newest_change(ids)
            except Exception:
                newest[module] = None
        turn.response["sources"] = presentation.sources(results, module_totals, newest)

    def _related_titles(self, state: dict[str, Any]) -> list[str]:
        """Open job titles that share a word with a search without results."""
        if state.get("entity") not in {"job", "professional", None}:
            return []
        from . import suggest

        try:
            titles = suggest.related_titles(self._repo.collection, state.get("keywords") or [])
        except Exception:
            return []
        return [f"{title} jobs" for title in titles]

    # ------------------------------------------------------------------
    # Compare Anything (compare.py)
    # ------------------------------------------------------------------

    def _at_company(self, message: str, state: dict[str, Any]) -> TurnIntent | None:
        """People or jobs at the companies on screen, or at a named company."""
        found = at_company(message)
        if not found:
            return None
        what, name = found
        if name:
            docs = self._repo.find_by_titles("company", [name], limit=1)
            names = [str(d["title"]) for d in docs]
        elif state.get("entity") == "company":
            docs = self._repo.fetch_by_ids(
                [e["doc_id"] for e in latest_page(state) if e.get("doc_id")][:8]
            )
            names = [str(d["title"]) for d in docs]
        else:
            return None
        if not names:
            return None
        intent = interpret(what, {})
        if intent.action != "search" or intent.conflict:
            return None
        if intent.set_entity not in {"job", "professional", "product"}:
            intent.set_entity = "professional"
        intent.set_filters["company"] = names if len(names) > 1 else names[0]
        intent.strict_filters.append("company")
        intent.transition = "new_search"
        intent.transition_reason = "records of the named companies"
        intent.remove_location = True  # the companies already say where
        return intent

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
        return latest_page(state)[: settings.compare_max_items], None

    def _compare_entry(self, state: dict[str, Any], doc: dict[str, Any]) -> dict[str, Any]:
        """The history entry of a record: its number when the list shows it."""
        doc_id = str(doc.get("_id"))
        for entry in numbered_list(state):
            if doc_id in {entry.get("doc_id"), entry.get("key")}:
                return {**entry, "doc_id": doc_id, "title": entry.get("title") or doc.get("title")}
        payload = SearchService._result_payload(doc, 0.0, ["compared"])
        return {
            "key": f"{payload['entity_type']}:{payload['entity_id']}", "doc_id": doc_id,
            "title": payload["title"], "url": payload.get("url"), "position": None,
        }

    def _compare(
        self, turn: PreparedTurn, intent: TurnIntent, state, history, limit
    ) -> None:
        turn.action = "compare"
        current = turn.state.get("comparison") or {}
        ids = turn.options.get("compare_ids") if turn.silent else None
        if ids is not None:
            self._compare_ids(turn, intent, list(dict.fromkeys(ids)), history)
            return
        message = turn.user_message
        change = compare.edit_in(message)
        if change:
            self._edit_comparison(turn, intent, list(current.get("ids") or []), change, history)
            return
        names, entity = compare.names_in(message)
        if names:
            self._compare_names(turn, intent, names, entity, history)
            return
        query = compare.query_in(message.casefold().strip(" .!?"))
        if query and not self._same_topic(state, query):
            if not self._search_to_compare(turn, query):
                return
            state = turn.state
        meant = compare.named_module(message)
        on_screen = current.get("entity") if current.get("active") else state.get("entity")
        if not query and meant and on_screen and meant != on_screen and state.get("last_results"):
            turn.action = "clarify"
            turn.fallback_answer = (
                f"Your current results are {entity_label(on_screen, 2)}, not {entity_label(meant, 2)}. "
                f"Search for {entity_label(meant, 2)} first, then I can compare them."
            )
            return
        if not query and intent.ref_mode in {None, "all"} and current.get("active") and not re.search(
            r"\b(?:results?|list)\b", message, re.I
        ):
            # "Which one has more experience?" is about the records compared.
            self._compare_ids(turn, intent, list(current.get("ids") or []), history)
            return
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
        docs = self._repo.fetch_by_ids([e["doc_id"] for e in entries if e.get("doc_id")])
        by_id = {str(d.get("_id")): d for d in docs if compare.available(d)}
        pairs = [(e, by_id[e["doc_id"]]) for e in entries if e.get("doc_id") in by_id]
        self._show_comparison(turn, intent, pairs, len(entries) - len(pairs), note, history)

    @staticmethod
    def _same_topic(state: dict[str, Any], query: str) -> bool:
        """The list on screen already answers "the first five executive chef jobs"."""
        plan = interpret(query, {})
        if plan.set_entity and plan.set_entity != state.get("entity"):
            return False
        words = {singular(w) for w in re.findall(r"[a-z0-9&]+", " ".join(
            [*(state.get("keywords") or []), *(str(v) for v in (state.get("filters") or {}).values())]
        ).casefold())}
        asked = set(plan.set_keywords or []) | {str(v) for v in plan.set_filters.values() if isinstance(v, str)}
        place = (plan.set_location or {}).get("city")
        return bool(state.get("last_results")) and asked <= words and (
            not place or place == (state.get("location") or {}).get("city")
        )

    def _search_to_compare(self, turn: PreparedTurn, query: str) -> bool:
        """Run the search inside "compare the first five executive chef jobs"."""
        intent = interpret(query, {})
        intent.transition = "new_search"
        fresh = apply_intent(turn.state, intent)
        phrases.keep_title(fresh, message=query, weak_entity=intent.plan is None or intent.plan.entity_source not in {"text", "intent"})
        fresh.update({"near": turn.near, "interactive": turn.interactive, "original_query": query,
                      "location_any": not has_location(fresh)})
        result = self._first_page(fresh, settings.compare_max_items)
        found = result.get("results") or []
        turn.state = fresh
        if len(found) < 2:
            fresh["last_results"] = fresh["current_list"] = []
            turn.fallback_answer = (
                f"I found {len(found) or 'no'} current {entity_label(fresh.get('entity'), len(found))} for "
                f"“{query}”, so there is nothing to compare."
            )
            return False
        record_results(fresh, found)
        fresh["more_available"] = bool(result.get("has_more"))
        return True

    def _compare_ids(
        self, turn: PreparedTurn, intent: TurnIntent, ids: list[str], history
    ) -> None:
        if not ids:
            turn.state["comparison"] = None
            turn.fallback_answer = "The comparison is empty now. Pick records to compare, or name them."
            return
        most = settings.compare_max_items
        if len(ids) > most:
            turn.action = "clarify"
            turn.fallback_answer = f"You can compare up to {most} records at once. Remove {len(ids) - most} first."
            return
        if len({i.partition(":")[0] for i in ids}) > 1:
            turn.action = "clarify"
            turn.fallback_answer = (
                "I can only compare records of the same kind, for example two companies or two jobs."
            )
            return
        docs = [d for d in self._repo.fetch_by_ids(ids) if compare.available(d)
                and d.get("entity_type") == ids[0].partition(":")[0]]
        pairs = [(self._compare_entry(turn.state, d), d) for d in docs]
        self._show_comparison(turn, intent, pairs, len(ids) - len(pairs), None, history)

    def _compare_names(
        self, turn: PreparedTurn, intent: TurnIntent, names: list[str], entity: str | None, history
    ) -> None:
        most = settings.compare_max_items
        if len(names) > most:
            turn.action = "clarify"
            turn.fallback_answer = f"You can compare up to {most} records at once."
            return
        found = compare.resolve_names(self._repo, names, entity)
        label = entity_label(found["entity"], 1) if entity else "record"
        if found["missing"]:
            turn.action = "clarify"
            listed = " or ".join(f"“{n}”" for n in found["missing"])
            turn.fallback_answer = f"I couldn't find a {label} called {listed} on Hozpitality."
            return
        if found["open"]:
            turn.action = "clarify"
            turn.response["comparison_choices"] = {
                "entity": found["entity"],
                "order": names,
                "chosen": {name: compare.choice(doc) for name, doc in found["found"].items()},
                "open": [
                    {"name": name, "options": [compare.choice(d) for d in docs]}
                    for name, docs in found["open"].items()
                ],
            }
            listed = " and ".join(f"“{n}”" for n in found["open"])
            turn.fallback_answer = (
                f"Several {entity_label(found['entity'], 2)} match {listed}. Which one do you mean?"
            )
            return
        docs = [found["found"][name] for name in names]
        docs = list({str(d["_id"]): d for d in docs}.values())
        entries = [self._compare_entry(turn.state, d) for d in docs]
        self._show_comparison(turn, intent, list(zip(entries, docs)), 0, None, history)

    def _edit_comparison(
        self, turn: PreparedTurn, intent: TurnIntent, ids: list[str], change: tuple[str, str], history
    ) -> None:
        kind, what = change
        target = None
        if kind != "clear":
            positions, mode, _ = parse_refs(what.casefold())
            refs = [p - 1 for p in positions if p > 0] if mode == "ordinal" else []
            if refs and kind == "remove":
                target = ids[refs[0]] if refs[0] < len(ids) else None
            elif refs:
                numbered = numbered_list(turn.state)
                target = numbered[refs[0]].get("doc_id") if refs[0] < len(numbered) else None
            elif kind == "remove":
                docs = self._repo.fetch_by_ids(ids)
                target = next((str(d["_id"]) for d in docs
                               if what.casefold() in str(d.get("title") or "").casefold()), None)
            else:
                entity = ids[0].partition(":")[0] if ids else None
                found = compare.resolve_names(self._repo, [what], entity)
                if found["open"]:
                    turn.action = "clarify"
                    options = found["open"][what]
                    turn.response["comparison_choices"] = {
                        "entity": found["entity"], "order": [*ids, what],
                        "chosen": {str(d["_id"]): compare.choice(d) for d in self._repo.fetch_by_ids(ids)},
                        "open": [{"name": what, "options": [compare.choice(d) for d in options]}],
                    }
                    turn.fallback_answer = f"Several records match “{what}”. Which one do you mean?"
                    return
                target = str(found["found"][what]["_id"]) if what in found["found"] else None
            if not target:
                turn.action = "clarify"
                turn.fallback_answer = f"I couldn't find “{what}” to {kind}."
                return
        changed = compare.edited(ids, kind, target)
        if len(changed) == 1:
            turn.state["comparison"] = {"entity": changed[0].partition(":")[0], "ids": changed, "active": False}
            turn.fallback_answer = "One record is left. Add another one to compare."
            return
        self._compare_ids(turn, intent, changed, history)

    def _show_comparison(
        self, turn: PreparedTurn, intent: TurnIntent, pairs: list[tuple[dict, dict]], missing: int,
        note: str | None, history,
    ) -> None:
        if len(pairs) < 2:
            turn.fallback_answer = (
                "I need at least two current records to compare. Add another one."
                if pairs and not missing
                else "Those records are no longer available, so I can't compare them. Try running the search again."
            )
            return
        if missing:
            extra = f"{missing} of the requested records {'is' if missing == 1 else 'are'} no longer available."
            note = f"{note} {extra}" if note else extra
        entries_ok = [p[0] for p in pairs]
        docs_ok = [p[1] for p in pairs]
        kinds = {str(d.get("entity_type")) for d in docs_ok}
        count_jobs = getattr(self._repo, "open_job_counts", None)
        if callable(count_jobs) and "company" in kinds:
            counts = count_jobs([SearchService.doc_entity_id(d) for d in docs_ok])
            for doc in docs_ok:
                doc["_open_jobs"] = counts.get(SearchService.doc_entity_id(doc)) or None
        certificates = getattr(self._repo, "certifications", None)
        if callable(certificates) and "professional" in kinds:
            try:
                names = certificates([str(d["_id"]) for d in docs_ok])
            except Exception:
                names = {}
            for doc in docs_ok:
                doc["_certifications"] = names.get(str(doc["_id"]))
        comparison = answers.build_comparison(entries_ok, docs_ok, intent.compare_fields)
        comparison["max_items"] = settings.compare_max_items
        results = [
            {
                **SearchService._result_payload(doc, 0.0, ["compared"]),
                "number": entry.get("position"),
            }
            for entry, doc in pairs
        ]
        for item, result in zip(comparison["items"], results):
            item["url"] = item.get("url") or result.get("url")
        if len(kinds) == 1:
            comparison["highlights"] = compare.highlights(docs_ok, comparison)
            wanted = " ".join(
                [*(turn.state.get("keywords") or []),
                 *(filter_rules.text_of(v, " ") for v in (turn.state.get("filters") or {}).values()
                   if isinstance(v, (str, list)))]
            )
            own_text = getattr(self._repo, "_own_text", None) or (lambda d: str(d.get("ai_search_text") or ""))
            if not turn.silent:
                comparison["recommendation"] = compare.recommendation(
                    turn.user_message.casefold(), docs_ok, comparison, own_text, wanted or None
                )
            turn.state["comparison"] = {
                "entity": next(iter(kinds)), "ids": comparison["ids"], "active": True,
            }
        turn.response.update(
            {"results": results, "comparison": comparison, "message": note}
        )
        advice = (comparison.get("recommendation") or {}).get("text")
        if advice:
            turn.fallback_answer = f"{note} {advice}" if note else advice
        elif turn.interactive and len(kinds) == 1 and not intent.compare_fields:
            text = compare.summary(comparison, next(iter(kinds)))
            turn.fallback_answer = f"{note} {text}" if note else text
        else:
            turn.fallback_answer = answers.comparison_answer(
                comparison, intent.compare_fields, note
            )
        turn.allowed_urls = {r["url"] for r in results if r.get("url")}
        turn.allowed_counts = set(range(0, len(results) + 1))
        if advice:
            return  # exact and criterion-bound: nothing for a model to add
        turn.llm_kind = "compare"
        turn.llm_messages = answers.build_messages(
            "compare",
            user_message=turn.user_message or "Compare these records.",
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
