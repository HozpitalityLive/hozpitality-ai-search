from __future__ import annotations

import asyncio
import hmac
import json
import logging
from datetime import date
from typing import Any, AsyncIterator

from fastapi import (
    APIRouter,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from . import alerts, analytics, answers, job_ai, location, paging, personalize, presentation, suggest
from .auth import bearer_token, get_verifier
from .chat_service import PreparedTurn, SearchExpired
from .config import settings
from .container import get_container
from .conversation import ConversationConflict, ConversationForbidden
from .db import ping
from .observability import (
    configure_logging,
    log_event,
    metrics,
    request_context,
    set_conversation_id,
)
from .ollama_client import LlmUnavailable
from .query_understanding import clarification_for, understand
from .schemas import (
    ChatRequest,
    ChatResponse,
    ConversationView,
    Module,
    AlertResults,
    EventsRequest,
    PreferenceRequest,
    SaveSearchRequest,
    SearchRequest,
    SearchResponse,
    UpdateSavedRequest,
)
from .security import (
    api_key_valid,
    rate_limiter,
    trusted_user_id,
    valid_conversation_id,
)
from .dialogue import interpret
from .state import (
    apply_intent,
    empty_state,
    normalize_state,
    public_state,
    restore_search,
    saved_search,
)
from .user_data import owner_key

router = APIRouter(tags=["MongoDB Search", "AI Chat"])


# ---------------------------------------------------------------------------
# Request guards
# ---------------------------------------------------------------------------


def _client_key(host: str | None, headers: Any, user_id: str | None) -> str:
    if user_id:
        return f"user:{user_id}"
    # Only trust X-Real-IP when the request comes from the local reverse proxy.
    if host in {"127.0.0.1", "::1"} and headers.get("x-real-ip"):
        return f"ip:{headers.get('x-real-ip')}"
    return f"ip:{host or 'unknown'}"


def _guard(
    request: Request, kind: str, api_key: str | None, user_header: str | None
) -> str | None:
    if not api_key_valid(api_key or request.query_params.get("api_key")):
        metrics.incr("auth_rejected")
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    user_id = get_verifier().user_id(
        bearer_token(request.headers.get("authorization"))
    ) or trusted_user_id(user_header)
    limit = (
        settings.rate_limit_chat_per_minute
        if kind == "chat"
        # Type-ahead fires on (debounced) keystrokes.
        else settings.rate_limit_search_per_minute * 4
        if kind == "suggest"
        # Scrolling and chips are searches, not questions for the assistant.
        else settings.rate_limit_search_per_minute
        if kind == "page"
        else settings.rate_limit_search_per_minute
    )
    allowed, retry_after = rate_limiter.allow(
        f"{kind}:{_client_key(request.client.host if request.client else None, request.headers, user_id)}",
        limit,
    )
    if not allowed:
        metrics.incr("rate_limited")
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please slow down.",
            headers={"Retry-After": str(max(1, int(retry_after)))},
        )
    return user_id


# ---------------------------------------------------------------------------
# Search (Phase 1/2) - unchanged contract
# ---------------------------------------------------------------------------


def _run_search(**kwargs: Any) -> SearchResponse:
    try:
        return SearchResponse(**get_container().search.search(**kwargs))
    except HTTPException:
        raise
    except Exception as exc:
        metrics.incr("search_errors")
        log_event("search_error", level=logging.ERROR, error=type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="MongoDB search unavailable"
        ) from exc


@router.get("/search", response_model=SearchResponse)
def search_get(
    request: Request,
    response: Response,
    q: str = Query(min_length=1, max_length=300),
    entity: str | None = None,
    city: str | None = Query(default=None, max_length=120),
    country: str | None = Query(default=None, max_length=120),
    status: str | None = Query(default=None, max_length=80),
    is_live: bool | None = None,
    limit: int = Query(default=5, ge=1, le=5),
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> SearchResponse:
    with request_context(x_request_id) as rid:
        response.headers["X-Request-ID"] = rid
        _guard(request, "search", x_api_key, x_user_id)
        metrics.incr("search_requests")
        return _run_search(
            query=q,
            entity=entity,
            city=city,
            country=country,
            status=status,
            is_live=is_live,
            limit=min(limit, 5),
        )


@router.post("/search", response_model=SearchResponse)
def search_post(
    body: SearchRequest,
    request: Request,
    response: Response,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> SearchResponse:
    with request_context(x_request_id) as rid:
        response.headers["X-Request-ID"] = rid
        _guard(request, "search", x_api_key, x_user_id)
        metrics.incr("search_requests")
        return _run_search(
            query=body.q,
            entity=body.entity,
            city=body.city,
            country=body.country,
            status=body.status,
            is_live=body.is_live,
            limit=min(body.limit, 5),
        )


@router.get("/search/understand")
def search_understand(
    request: Request,
    q: str = Query(min_length=1, max_length=300),
    conversation_id: str | None = Query(default=None, max_length=128),
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict:
    owner = _guard(request, "search", x_api_key, x_user_id)
    plan = understand(q)
    plan.clarification = clarification_for(plan)
    data = plan.as_dict()
    data["location"] = {
        "city": plan.city,
        "country": plan.country,
        "raw": plan.location_text,
    }
    data["is_new_search"] = True
    data["is_context_continuation"] = False
    if conversation_id:
        # Dry run against a conversation: how would this message change the
        # current search state? Nothing is saved.
        conversation = _conversation_or_404(conversation_id, owner)
        state = normalize_state(conversation.get("state") or {})
        intent = interpret(q, state)
        data["turn"] = intent.as_dict()
        if intent.action == "search":
            preview = apply_intent(state, intent)
            context = dict(preview.get("last_transition") or {})
            data["resulting_state"] = public_state(preview)
        else:
            context = {
                "transition": intent.transition or "continuation",
                "reason": intent.transition_reason,
            }
        data["context"] = context
        data["is_new_search"] = context.get("transition") in {
            "new_search",
            "faq",
            "facet",
        }
        data["is_context_continuation"] = context.get("transition") in {
            "modification",
            "continuation",
            "clarification_answer",
        }
    return data


@router.get("/search/health")
def search_health() -> dict:
    container = get_container()
    try:
        ping()
        count = container.repository.collection.estimated_document_count()
    except Exception as exc:
        log_event(
            "health_mongo_unavailable", level=logging.ERROR, error=type(exc).__name__
        )
        raise HTTPException(status_code=503, detail="MongoDB unavailable") from exc
    return {
        "ok": True,
        "service": "hozpitality-ai-search",
        "database": settings.mongodb_database,
        "collection": settings.mongodb_collection,
        "chat_collection": settings.chat_collection,
        "documents": count,
        "semantic_search_enabled": container.search.semantic.enabled,
        "llm_fallback_enabled": container.search.llm.enabled,
        "chat_enabled": container.llm.enabled,
        "chat_model": container.llm.model,
        "llm_circuit": container.llm.breaker.state,
    }


@router.get("/metrics")
def metrics_view(
    request: Request,
    x_api_key: str | None = Header(default=None),
) -> dict:
    if not api_key_valid(x_api_key or request.query_params.get("api_key")):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    container = get_container()
    return {**metrics.snapshot(), "llm_circuit": container.llm.breaker.state}


# ---------------------------------------------------------------------------
# Chat (Phase 3/4)
# ---------------------------------------------------------------------------


def _chat_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, ConversationConflict):
        metrics.incr("chat_conflicts")
        return HTTPException(
            status_code=409,
            detail="The conversation was updated by another request. Please retry.",
        )
    if isinstance(exc, SearchExpired):
        return HTTPException(
            status_code=410, detail="These results have expired. Please run the search again."
        )
    if isinstance(exc, paging.InvalidCursor):
        return HTTPException(status_code=422, detail="Invalid page cursor")
    if isinstance(exc, ConversationForbidden):
        return HTTPException(status_code=404, detail="Conversation not found")
    metrics.incr("chat_errors")
    log_event(
        "chat_error",
        level=logging.ERROR,
        error=type(exc).__name__,
        detail=str(exc)[:200],
    )
    return HTTPException(status_code=503, detail="AI chat is temporarily unavailable")


def _job_draft_guard(key: str | None) -> None:
    """Django's job drafting key and the shared rate limit."""
    expected = settings.job_draft_api_key
    if not expected:
        raise HTTPException(status_code=503, detail="Job drafting is not configured")
    if not key or not hmac.compare_digest(key, expected):
        metrics.incr("auth_rejected")
        raise HTTPException(status_code=401, detail="Invalid key")
    allowed, retry_after = rate_limiter.allow("job-draft", settings.rate_limit_chat_per_minute)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please slow down.",
            headers={"Retry-After": str(max(1, int(retry_after)))},
        )


@router.post("/chat/job-section")
def chat_job_section(
    body: dict[str, Any],
    x_job_draft_key: str | None = Header(default=None),
) -> dict[str, Any]:
    """Improve one section of a job post (server-to-server only). Writes nothing."""
    _job_draft_guard(x_job_draft_key)
    try:
        return job_ai.improve_section(
            str(body.get("job_title") or ""),
            str(body.get("section") or ""),
            str(body.get("action") or ""),
            tone=str(body.get("tone") or ""),
            content=body.get("content"),
            brief=body.get("brief"),
            llm=get_container().llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/chat/job-draft")
def chat_job_draft(
    body: dict[str, Any],
    request: Request,
    x_job_draft_key: str | None = Header(default=None),
) -> dict[str, Any]:
    """Full job draft for Django's "Post Job with AI" (server-to-server only).

    Django calls this only when the title is not already in its Job table.
    The LLM picks options from the job_ai_options list. Writes nothing.
    """
    _job_draft_guard(x_job_draft_key)
    container = get_container()
    if body.get("questions_only"):
        try:
            count = int(body.get("question_count") or 2)
        except (TypeError, ValueError):
            count = 2
        return job_ai.generate_questions(
            str(body.get("job_title") or ""),
            city=str(body.get("city") or ""),
            country=str(body.get("country") or ""),
            count=count,
            llm=container.llm,
        )
    try:
        options = job_ai.load_options(
            container.repository.collection.database[settings.job_ai_options_collection]
        )
    except Exception as exc:
        log_event("job_ai_options_error", level=logging.WARNING, error=type(exc).__name__)
        options = {}
    if isinstance(body.get("brief"), dict):
        # The employer's full brief: nothing is written from the title alone.
        return job_ai.generate_from_brief(
            str(body.get("job_title") or ""), body["brief"], options=options, llm=container.llm
        )
    result = job_ai.generate(
        str(body.get("job_title") or ""),
        city=str(body.get("city") or ""),
        country=str(body.get("country") or ""),
        options=options,
        llm=container.llm,
    )
    result["description"] = job_ai.compose_description(result["draft"])
    return result


@router.get("/chat/suggest")
def chat_suggest(
    request: Request,
    response: Response,
    q: str = Query(default="", max_length=120),
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    """Type-ahead for the chat box (declared before /chat/{conversation_id})."""
    _guard(request, "suggest", x_api_key, x_user_id)
    response.headers["Cache-Control"] = "public, max-age=60"
    try:
        items = suggest.suggest(get_container().repository.collection, q)
    except Exception as exc:
        log_event("suggest_error", level=logging.ERROR, error=type(exc).__name__)
        items = []
    try:
        groups = suggest.suggest_groups(get_container().repository.collection, q)
    except Exception as exc:
        log_event("suggest_error", level=logging.ERROR, error=type(exc).__name__)
        groups = []
    return {"suggestions": items, "groups": groups}


# -- Private data: declared before /chat/{conversation_id} -------------------


def _private(response: Response) -> None:
    response.headers["Cache-Control"] = "private, no-store"


def _data_call(call, *args: Any, **kwargs: Any) -> Any:
    try:
        return call(*args, **kwargs)
    except Exception as exc:
        log_event("user_data_error", level=logging.ERROR, error=type(exc).__name__)
        raise HTTPException(status_code=503, detail="Search history is unavailable") from exc


@router.get("/chat/history")
def history_list(
    request: Request,
    response: Response,
    limit: int = Query(default=8, ge=1, le=20),
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    """Recent searches of this member, or of this guest session."""
    owner = owner_key(_guard(request, "search", x_api_key, x_user_id), x_session_id)
    _private(response)
    return {"items": jsonable_encoder(_data_call(get_container().user_data.recent, owner, limit))}


@router.delete("/chat/history")
def history_clear(
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    owner = owner_key(_guard(request, "search", x_api_key, x_user_id), x_session_id)
    return {"deleted": _data_call(get_container().user_data.forget, owner)}


@router.delete("/chat/history/{item_id}")
def history_delete(
    item_id: str,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    owner = owner_key(_guard(request, "search", x_api_key, x_user_id), x_session_id)
    return {"deleted": _data_call(get_container().user_data.forget, owner, item_id)}


def _member(request: Request, api_key: str | None, user_header: str | None) -> str:
    user_id = _guard(request, "search", api_key, user_header)
    if not user_id:
        raise HTTPException(status_code=401, detail="Sign in to use saved searches")
    return user_id


@router.get("/chat/saved")
def saved_list(
    request: Request,
    response: Response,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    owner = str(owner_key(_member(request, x_api_key, x_user_id), None))
    _private(response)
    return {"items": jsonable_encoder(_data_call(get_container().user_data.list_saved, owner))}


@router.post("/chat/saved", status_code=201)
def saved_create(
    body: SaveSearchRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    """Keep a search of the member's own conversation, from its stored state."""
    user_id = _member(request, x_api_key, x_user_id)
    conversation = _conversation_or_404(body.conversation_id, user_id)
    state = normalize_state(conversation.get("state") or {})
    if body.search_id and not restore_search(state, body.search_id):
        raise HTTPException(status_code=410, detail="These results have expired. Please run the search again.")
    if not state.get("search_id"):
        raise HTTPException(status_code=422, detail="There is no search to save yet")
    search = saved_search(state)
    if body.frequency not in {None, "off"} and alerts.module_of(search) is None:
        raise HTTPException(
            status_code=422,
            detail="Pick one module (for example Jobs) first. An alert watches one kind of record.",
        )
    owner = str(owner_key(user_id, None))
    try:
        item = _data_call(
            get_container().user_data.save, owner,
            title=" ".join((body.title or presentation.understood(state)).split()),
            query=str(state.get("original_query") or ""),
            search=search, frequency=body.frequency, channels=body.channels, replace_id=body.replace_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Saved search not found") from exc
    if item is None:
        raise HTTPException(
            status_code=409,
            detail=f"You can keep up to {settings.saved_max_items} saved searches. Delete one first.",
        )
    metrics.incr("searches_saved")
    tracker = get_container().tracker
    about = {"module": item["module"], "conversation_id": body.conversation_id, "search_id": state.get("search_id")}
    tracker.record("search_saved", owner=owner, **about)
    if item["frequency"] != "off":
        tracker.record("alert_created", owner=owner, **about, frequency=item["frequency"])
    return jsonable_encoder(item)


@router.patch("/chat/saved/{item_id}")
def saved_update(
    item_id: str,
    body: UpdateSavedRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    owner = str(owner_key(_member(request, x_api_key, x_user_id), None))
    item = _data_call(
        get_container().user_data.update_saved, owner, item_id, body.model_dump(exclude_none=True)
    )
    if item is None:
        raise HTTPException(status_code=404, detail="Saved search not found")
    return jsonable_encoder(item)


@router.delete("/chat/saved/{item_id}")
def saved_delete(
    item_id: str,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict[str, Any]:
    owner = str(owner_key(_member(request, x_api_key, x_user_id), None))
    return {"deleted": _data_call(get_container().user_data.delete_saved, owner, item_id)}


@router.get("/chat/discover")
def chat_discover(
    request: Request,
    response: Response,
    city: str | None = Query(default=None, max_length=80),
    country: str | None = Query(default=None, max_length=80),
    page: int = Query(default=0, ge=0, le=50),
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    """Starting points for an empty chat, all from current records."""
    user_id = _guard(request, "search", x_api_key, x_user_id)
    _private(response)
    container = get_container()
    repository = container.repository
    place = location.visitor_place(repository, user_id, {"city": city, "country": country})
    try:
        return personalize.discover(
            container, owner=owner_key(user_id, x_session_id), user_id=user_id, place=place, page=page
        )
    except Exception as exc:
        log_event("discover_error", level=logging.ERROR, error=type(exc).__name__)
        return {"sections": [], "location": place}


@router.post("/chat/preferences")
def chat_preferences(
    body: PreferenceRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    """Dismiss a suggestion, remove an interest, clear or switch off personal
    suggestions. Search itself never reads these."""
    owner = owner_key(_guard(request, "search", x_api_key, x_user_id), x_session_id)
    if not owner:
        raise HTTPException(status_code=422, detail="A session is required")
    result = _data_call(get_container().user_data.set_preferences, owner, body.action, body.value)
    return {"personalized": result["personalized"]}


@router.post("/chat/events", status_code=202)
def chat_events(
    body: EventsRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict[str, int]:
    """What only the browser sees: opened results and abandoned searches."""
    user_id = _guard(request, "suggest", x_api_key, x_user_id)
    owner, tracker = owner_key(user_id, body.session_id), get_container().tracker
    place = body.context.model_dump(include={"city", "country"}) if body.context else {}
    for event in body.events:
        fields = event.model_dump(exclude_none=True, exclude={"type"})
        if event.entity_id:
            fields["module"] = event.entity_id.partition(":")[0]
        tracker.record(
            event.type, owner=owner, **fields,
            city=location.clean_city(place.get("city")), country=location.clean_country(place.get("country")),
        )
    return {"accepted": len(body.events)}


# -- Server to server (Django) -------------------------------------------------


def _internal(key: str | None) -> None:
    """Django's own key; never sent to a browser."""
    expected = settings.internal_api_key
    if not expected:
        raise HTTPException(status_code=503, detail="Internal access is not configured")
    if not key or not hmac.compare_digest(key.encode(), expected.encode()):
        metrics.incr("auth_rejected")
        raise HTTPException(status_code=401, detail="Invalid key")


@router.post("/chat/internal/alerts/run")
def alerts_run(
    limit: int = Query(default=50, ge=1, le=200), x_internal_key: str | None = Header(default=None)
) -> dict[str, Any]:
    _internal(x_internal_key)
    return _data_call(get_container().alerts.run_due, limit)


@router.post("/chat/internal/alerts/ack")
def alerts_ack(body: AlertResults, x_internal_key: str | None = Header(default=None)) -> dict[str, int]:
    _internal(x_internal_key)
    results = [r.model_dump() for r in body.results]
    return {"updated": _data_call(get_container().alerts.acknowledge, results)}


@router.get("/chat/internal/analytics")
def analytics_report(
    start: date,
    end: date,
    country: str | None = Query(default=None, max_length=80),
    module: Module | None = None,
    x_internal_key: str | None = Header(default=None),
) -> dict[str, Any]:
    """The search report for the staff-only admin page."""
    _internal(x_internal_key)
    if end < start or (end - start).days > 366:
        raise HTTPException(status_code=422, detail="Choose a period of up to 366 days")
    container = get_container()

    def titles(ids: list[str]) -> dict[str, str]:
        return {str(d["_id"]): str(d.get("title") or "") for d in container.repository.fetch_by_ids(ids)}

    report = _data_call(container.tracker.report, start, end, country=country, module=module, titles=titles)
    clicks = [] if module not in {None, "job"} else _data_call(
        analytics.member_job_clicks, container.tracker.events, start, end
    )
    return {**report, "member_job_clicks": clicks}


@router.post("/chat", response_model=ChatResponse)
def chat_post(
    body: ChatRequest,
    request: Request,
    response: Response,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> ChatResponse:
    with request_context(x_request_id, body.conversation_id) as rid:
        response.headers["X-Request-ID"] = rid
        owner = _guard(request, "page" if body.operation else "chat", x_api_key, x_user_id)
        metrics.incr("chat_requests")
        try:
            result = get_container().chat.chat(
                message=body.message,
                conversation_id=body.conversation_id,
                limit=body.page_size or body.limit,
                owner_id=owner,
                options=_turn_options(body, owner),
            )
        except Exception as exc:
            error = _chat_error(exc)
            _track_failure(error, body.conversation_id)
            raise error from exc
        return ChatResponse(**result, request_id=rid)


def _track_failure(error: HTTPException, conversation_id: str | None) -> None:
    # Conflicts, expired lists and bad cursors are the client's to retry.
    if error.status_code >= 500:
        get_container().tracker.record("search_failed", conversation_id=conversation_id)


def _turn_options(body: ChatRequest, owner: str | None) -> dict[str, Any] | None:
    """Structured fields plus who the search history belongs to."""
    options = body.options()
    if not options:
        return None
    key = owner_key(owner, options.pop("session_id", None))
    if key:
        options["history_key"] = key
    return options


def _conversation_or_404(conversation_id: str, owner: str | None) -> dict[str, Any]:
    if not valid_conversation_id(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    conversation = get_container().conversations.get(conversation_id)
    if not conversation or (
        conversation.get("owner_id") and conversation.get("owner_id") != owner
    ):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@router.get("/chat/{conversation_id}", response_model=ConversationView)
def chat_get(
    conversation_id: str,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> ConversationView:
    owner = _guard(request, "search", x_api_key, x_user_id)
    conversation = _conversation_or_404(conversation_id, owner)
    return ConversationView(
        conversation_id=conversation_id,
        state=public_state(normalize_state(conversation.get("state") or {})),
        messages=jsonable_encoder(conversation.get("messages") or []),
        updated_at=conversation.get("updated_at"),
    )


@router.post("/chat/{conversation_id}/reset")
def chat_reset(
    conversation_id: str,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> dict:
    owner = _guard(request, "chat", x_api_key, x_user_id)
    _conversation_or_404(conversation_id, owner)
    state = empty_state()
    get_container().conversations.update_state(conversation_id, state, "reset")
    metrics.incr("chat_action_reset")
    return {
        "conversation_id": conversation_id,
        "action": "reset",
        "answer": "Sure — starting a new search. What are you looking for?",
        "state": public_state(state),
    }


# ---------------------------------------------------------------------------
# Streaming (shared by WebSocket and SSE)
# ---------------------------------------------------------------------------


async def stream_turn(
    *,
    message: str,
    conversation_id: str | None,
    limit: int,
    owner: str | None,
    request_id: str,
    stop: asyncio.Event,
    options: dict[str, Any] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield protocol events for one chat turn.

    start -> results -> delta* -> final -> completion   (or error)
    """
    container = get_container()
    chat = container.chat
    try:
        turn: PreparedTurn = await run_in_threadpool(
            chat.prepare,
            message=message,
            conversation_id=conversation_id,
            limit=limit,
            owner_id=owner,
            **({"options": options} if options else {}),
        )
    except Exception as exc:
        error = _chat_error(exc)
        _track_failure(error, conversation_id)
        yield {
            "type": "error",
            "request_id": request_id,
            "data": {"message": error.detail, "code": error.status_code},
        }
        return

    cid = turn.conversation_id
    set_conversation_id(cid)
    base = {"request_id": request_id, "conversation_id": cid}
    yield {**base, "type": "start"}
    preview = {k: v for k, v in turn.response.items() if k != "answer"}
    yield {**base, "type": "results", "data": jsonable_encoder(preview)}

    text: str | None = None
    stopped = False
    if turn.llm_messages:
        parts: list[str] = []
        # The model streams JSON; only the decoded "answer" text is shown live.
        visible_text = answers.AnswerTextStreamer()
        stream = chat.llm.astream(turn.llm_messages, max_tokens=turn.max_tokens)
        try:
            async for delta in stream:
                parts.append(delta)
                visible = visible_text.feed(delta)
                if visible:
                    yield {**base, "type": "delta", "data": {"text": visible}}
                if stop.is_set():
                    stopped = True
                    break
            text = None if stopped else "".join(parts)
        except LlmUnavailable as exc:
            chat.note_fallback(turn, exc.reason)
        finally:
            await stream.aclose()
        if stopped:
            chat.note_fallback(turn, "stopped")
    try:
        result = await run_in_threadpool(chat.finalize, turn, text)
    except Exception as exc:
        error = _chat_error(exc)
        yield {
            **base,
            "type": "error",
            "data": {"message": error.detail, "code": error.status_code},
        }
        return
    final = ChatResponse(**result, request_id=request_id)
    yield {**base, "type": "final", "data": jsonable_encoder(final)}
    yield {
        **base,
        "type": "completion",
        "data": {"status": "stopped" if stopped else "done"},
    }


STRUCTURED_FIELDS = tuple(
    name for name in ChatRequest.model_fields if name not in {"message", "conversation_id", "limit"}
)


def _parse_chat_payload(data: Any) -> ChatRequest:
    if not isinstance(data, dict):
        raise ValueError("Request must be a JSON object")
    structured = {
        name: data[name]
        for name in STRUCTURED_FIELDS
        if data.get(name) is not None
    }
    return ChatRequest(
        message=str(data.get("message") or ""),
        conversation_id=data.get("conversation_id") or None,
        limit=int(data.get("limit") or 5),
        **structured,
    )


@router.websocket("/chat/ws")
async def chat_websocket(websocket: WebSocket) -> None:
    api_key = websocket.query_params.get("api_key") or websocket.headers.get(
        "x-api-key"
    )
    if not api_key_valid(api_key):
        metrics.incr("auth_rejected")
        await websocket.close(code=4401, reason="unauthorized")
        return
    origin = (websocket.headers.get("origin") or "").rstrip("/")
    if settings.ws_allowed_origins and origin not in settings.ws_allowed_origins:
        metrics.incr("ws_origin_rejected")
        await websocket.close(code=4403, reason="origin not allowed")
        return
    await websocket.accept()
    owner = trusted_user_id(websocket.headers.get("x-user-id"))
    host = websocket.client.host if websocket.client else None
    rate_key = f"chat:{_client_key(host, websocket.headers, owner)}"
    metrics.incr("ws_connections")

    async def send(event: dict[str, Any]) -> bool:
        try:
            await websocket.send_json(event)
            return True
        except Exception:
            return False

    while True:
        try:
            data = await websocket.receive_json()
        except WebSocketDisconnect:
            return
        except (ValueError, TypeError):
            await send(
                {
                    "type": "error",
                    "data": {"message": "Invalid JSON message", "code": 400},
                }
            )
            continue
        except Exception:
            return

        kind = data.get("type", "chat") if isinstance(data, dict) else "chat"
        if kind == "ping":
            await send({"type": "pong"})
            continue
        if kind == "stop":
            continue  # nothing in progress
        if kind == "auth":
            # {"type": "auth", "token": "<site access token>"}; sent once after
            # connecting so the token never appears in a URL or access log.
            token = data.get("token") if isinstance(data, dict) else None
            verified = await run_in_threadpool(
                get_verifier().user_id, token if isinstance(token, str) else None
            )
            if verified:
                owner = verified
                rate_key = f"chat:{_client_key(host, websocket.headers, owner)}"
            await send({"type": "auth", "data": {"authenticated": bool(verified)}})
            continue

        with request_context(
            data.get("request_id") if isinstance(data, dict) else None
        ) as rid:
            try:
                body = _parse_chat_payload(data)
            except (ValidationError, ValueError) as exc:
                await send(
                    {
                        "type": "error",
                        "request_id": rid,
                        "data": {
                            "message": f"Invalid request: {exc.__class__.__name__}",
                            "code": 422,
                        },
                    }
                )
                continue
            # Another page, a chip or a filter is a search, not a question for
            # the assistant: it has its own limit and costs guests nothing.
            allowed, retry_after = rate_limiter.allow(
                rate_key.replace("chat:", "page:", 1) if body.operation else rate_key,
                settings.rate_limit_search_per_minute
                if body.operation
                else settings.rate_limit_chat_per_minute,
            )
            if not allowed:
                metrics.incr("rate_limited")
                await send(
                    {
                        "type": "error",
                        "request_id": rid,
                        "data": {
                            "message": "Too many requests. Please slow down.",
                            "code": 429,
                            "retry_after": retry_after,
                        },
                    }
                )
                continue
            if owner is None and not body.operation and settings.guest_chat_turns_per_day > 0:
                guest_ok, guest_retry = rate_limiter.allow(
                    f"guest-day:{_client_key(host, websocket.headers, None)}",
                    settings.guest_chat_turns_per_day,
                    window_seconds=86_400,
                )
                if not guest_ok:
                    metrics.incr("guest_limit_reached")
                    await send(
                        {
                            "type": "error",
                            "request_id": rid,
                            "data": {
                                "message": "You have reached the guest limit. Sign in to keep chatting.",
                                "code": 429,
                                "retry_after": guest_retry,
                                "reason": "guest_limit",
                            },
                        }
                    )
                    continue
            metrics.incr("chat_requests")
            metrics.incr("chat_ws_requests")

            connected = await _run_ws_turn(websocket, send, body, owner, rid)
            if not connected:
                return


async def _run_ws_turn(
    websocket: WebSocket, send, body: ChatRequest, owner: str | None, rid: str
) -> bool:
    """Stream one chat turn while listening for stop/ping. Returns False on disconnect."""
    stop = asyncio.Event()
    flags = {"disconnected": False}

    async def produce(events: AsyncIterator[dict[str, Any]]) -> None:
        async for event in events:
            if not flags["disconnected"]:
                await send(event)

    producer = asyncio.create_task(
        produce(
            stream_turn(
                message=body.message,
                conversation_id=body.conversation_id,
                limit=body.page_size or body.limit,
                owner=owner,
                request_id=rid,
                stop=stop,
                options=_turn_options(body, owner),
            )
        )
    )
    while not producer.done():
        receiver = asyncio.create_task(websocket.receive_json())
        done, _ = await asyncio.wait(
            {producer, receiver}, return_when=asyncio.FIRST_COMPLETED
        )
        if receiver not in done:
            receiver.cancel()
            try:
                await receiver
            except (asyncio.CancelledError, Exception):
                pass
            continue
        try:
            incoming = receiver.result()
        except WebSocketDisconnect:
            # Client went away: stop generating but still persist the turn so
            # the conversation state matches what the user already saw.
            flags["disconnected"] = True
            stop.set()
            await producer
            return False
        except Exception:
            continue
        kind = incoming.get("type") if isinstance(incoming, dict) else None
        if kind == "stop":
            stop.set()
            metrics.incr("chat_stopped")
        elif kind == "ping":
            await send({"type": "pong"})
        else:
            await send(
                {
                    "type": "error",
                    "request_id": rid,
                    "data": {
                        "message": "A response is already in progress.",
                        "code": 409,
                    },
                }
            )
    try:
        producer.result()
    except Exception as exc:
        error = _chat_error(exc)
        await send(
            {
                "type": "error",
                "request_id": rid,
                "data": {"message": error.detail, "code": error.status_code},
            }
        )
    return True


@router.post("/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> StreamingResponse:
    """Server-Sent Events variant of the WebSocket protocol."""
    with request_context(x_request_id, body.conversation_id) as rid:
        # _guard may verify a bearer token over HTTP; keep it off the event loop.
        owner = await run_in_threadpool(
            _guard, request, "page" if body.operation else "chat", x_api_key, x_user_id
        )
    metrics.incr("chat_requests")
    stop = asyncio.Event()

    async def events() -> AsyncIterator[str]:
        with request_context(rid, body.conversation_id):
            async for event in stream_turn(
                message=body.message,
                conversation_id=body.conversation_id,
                limit=body.page_size or body.limit,
                owner=owner,
                request_id=rid,
                stop=stop,
                options=_turn_options(body, owner),
            ):
                if await request.is_disconnected():
                    stop.set()
                yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Request-ID": rid,
        },
    )


def register_mongo_search_routes(app) -> None:
    """Attach the AI search/chat routes to the existing V6 FastAPI application."""
    configure_logging()
    app.include_router(router)
    try:
        get_container().ensure_indexes()
    except Exception as exc:
        # Do not prevent the existing V6 API from booting if MongoDB is
        # temporarily unavailable. /search/health will report it.
        log_event("index_init_skipped", level=logging.WARNING, error=type(exc).__name__)
