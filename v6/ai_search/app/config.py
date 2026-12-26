from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


AI_SEARCH_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = AI_SEARCH_ROOT / ".env"

load_dotenv(ENV_FILE)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _list(name: str, default: str = "") -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


URL_TEMPLATE_ENTITIES = (
    "job",
    "professional",
    "company",
    "product",
    "article",
    "event",
    "award",
    "faq",
)


def _url_templates() -> dict[str, str]:
    templates: dict[str, str] = {}
    raw = os.getenv("PUBLIC_URL_TEMPLATES", "").strip()
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("PUBLIC_URL_TEMPLATES must be a JSON object")
        templates.update({str(k): str(v) for k, v in parsed.items() if v})
    for entity in URL_TEMPLATE_ENTITIES:
        value = os.getenv(f"URL_TEMPLATE_{entity.upper()}", "").strip()
        if value:
            templates[entity] = value
    for entity, template in templates.items():
        if entity not in URL_TEMPLATE_ENTITIES or not template.startswith(
            ("https://", "http://")
        ):
            raise ValueError(
                f"Invalid URL template for {entity!r}: must be an absolute http(s) URL"
            )
    return templates


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str = os.getenv(
        "MONGODB_URI",
        "mongodb://127.0.0.1:27017",
    )

    mongodb_database: str = os.getenv(
        "MONGODB_DATABASE",
        "mongoAdmin",
    )

    mongodb_collection: str = os.getenv(
        "MONGODB_COLLECTION",
        "search_documents",
    )

    chat_collection: str = os.getenv(
        "CHAT_COLLECTION",
        "ai_search_conversations",
    )

    mongodb_max_pool_size: int = _int(
        "MONGODB_MAX_POOL_SIZE",
        100,
    )

    mongodb_min_pool_size: int = _int(
        "MONGODB_MIN_POOL_SIZE",
        5,
    )

    mongodb_server_selection_timeout_ms: int = _int(
        "MONGODB_SERVER_SELECTION_TIMEOUT_MS",
        5000,
    )

    mongodb_connect_timeout_ms: int = _int(
        "MONGODB_CONNECT_TIMEOUT_MS",
        5000,
    )

    # Bounds every individual MongoDB query so a pathological regex can never
    # hold a worker thread indefinitely.
    mongodb_max_time_ms: int = _int("MONGODB_MAX_TIME_MS", 4000)

    max_results: int = min(
        _int("SEARCH_MAX_RESULTS", 5),
        5,
    )

    # Chat result pages. Requests without a page size keep the original 5.
    compare_max_items: int = max(2, min(_int("COMPARE_MAX_ITEMS", 5), 10))
    chat_page_size_max: int = max(5, min(_int("CHAT_PAGE_SIZE_MAX", 20), 50))
    # Candidate window per retrieval; it widens as the user pages deeper.
    search_window: int = 100
    search_window_max: int = _int("SEARCH_WINDOW_MAX", 1000)
    # Records read (small projection) to count filters that only exist as text
    # or dated entries. Larger sets are reported as "at least N".
    evidence_scan_limit: int = _int("SEARCH_EVIDENCE_SCAN_LIMIT", 8000)
    # Rank results near the visitor first when no location was asked for.
    location_preference_enabled: bool = _bool("LOCATION_PREFERENCE_ENABLED", True)

    fuzzy_threshold: int = _int(
        "SEARCH_FUZZY_THRESHOLD",
        82,
    )

    fuzzy_min_token_length: int = _int(
        "SEARCH_FUZZY_MIN_TOKEN_LENGTH",
        3,
    )

    # Optional base URL used to absolutize site-relative result links such as
    # "/jobs/123". Slugs are never turned into URLs.
    public_site_base_url: str = os.getenv("PUBLIC_SITE_BASE_URL", "").rstrip("/")

    # Public page routes per module, e.g. {"job": "https://www.hozpitality.com/<route>/{slug}"}.
    # The migration stores slugs (and ids) but not the site's route patterns,
    # so they must be configured; placeholders: {slug}, {id}. A module without
    # a template gets url=null (never guessed). Awards use their real
    # links.detail URL regardless.
    url_templates: dict[str, str] = field(default_factory=lambda: _url_templates())

    # --- Ollama / Qwen3 -----------------------------------------------------
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_query_model: str = os.getenv("OLLAMA_QUERY_MODEL", "qwen3:8b")
    ollama_chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:8b")
    # Chat answer generation timeout (whole request, including streaming).
    ollama_timeout_seconds: float = _float("OLLAMA_TIMEOUT_SECONDS", 60)
    # Query-understanding fallback is on the /search hot path, so it gets a
    # much shorter budget than answer generation.
    ollama_query_timeout_seconds: float = _float("OLLAMA_QUERY_TIMEOUT_SECONDS", 8)
    ollama_connect_timeout_seconds: float = _float("OLLAMA_CONNECT_TIMEOUT_SECONDS", 3)
    # Keep the model in GPU memory permanently ("-1m" = never unload). With
    # "30m" the first visitor after a quiet half hour waited for a cold load.
    ollama_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "-1m")
    # Shared secret for Django's server-to-server "Post Job with AI" call
    # (POST /chat/job-draft). Empty = the route is off.
    job_draft_api_key: str = os.getenv("JOB_DRAFT_API_KEY", "")
    job_ai_options_collection: str = os.getenv("JOB_AI_OPTIONS_COLLECTION", "job_ai_options")
    ollama_num_ctx: int = _int("OLLAMA_NUM_CTX", 4096)
    ollama_temperature: float = _float("OLLAMA_TEMPERATURE", 0.1)
    ollama_max_answer_tokens: int = _int("OLLAMA_MAX_ANSWER_TOKENS", 320)
    ollama_max_compare_tokens: int = _int("OLLAMA_MAX_COMPARE_TOKENS", 480)
    # Circuit breaker: after N consecutive failures, skip the LLM for a while
    # and answer deterministically instead of making every user wait.
    ollama_failure_threshold: int = _int("OLLAMA_FAILURE_THRESHOLD", 3)
    ollama_circuit_reset_seconds: float = _float("OLLAMA_CIRCUIT_RESET_SECONDS", 30)
    chat_llm_enabled: bool = _bool("CHAT_LLM_ENABLED", True)
    # Constrain answer generation to the {answer, suggestions} JSON schema via
    # Ollama structured output. Set false to fall back to prompt-only JSON.
    ollama_structured_output: bool = _bool("OLLAMA_STRUCTURED_OUTPUT", True)

    # --- Semantic search ------------------------------------------------------
    semantic_search_enabled: bool = (
        os.getenv("SEMANTIC_SEARCH_ENABLED", "false").casefold() == "true"
    )
    semantic_model: str = os.getenv(
        "SEMANTIC_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embeddings_collection: str = os.getenv(
        "EMBEDDINGS_COLLECTION", "ai_search_embeddings"
    )
    # Hospitality taxonomy written by the Django search-intelligence sync
    # (base/search_intelligence). Documents carry enrichment.concepts[].slug.
    taxonomy_collection: str = os.getenv("TAXONOMY_COLLECTION", "search_taxonomy")

    # --- Conversation memory ---------------------------------------------------
    chat_ttl_days: int = _int("CHAT_TTL_DAYS", 30)
    chat_max_messages: int = _int("CHAT_MAX_MESSAGES", 20)
    chat_max_history: int = _int("CHAT_MAX_RESULT_HISTORY", 50)
    chat_max_shown: int = _int("CHAT_MAX_SHOWN_IDS", 500)
    # Private per-user (or per-guest-session) search history and saved searches.
    history_collection: str = os.getenv("SEARCH_HISTORY_COLLECTION", "ai_search_history")
    saved_collection: str = os.getenv("SAVED_SEARCH_COLLECTION", "ai_saved_searches")
    alert_seen_collection: str = os.getenv("ALERT_SEEN_COLLECTION", "ai_alert_seen")
    preferences_collection: str = os.getenv("SEARCH_PREFERENCES_COLLECTION", "ai_user_prefs")
    events_collection: str = os.getenv("SEARCH_EVENTS_COLLECTION", "ai_search_events")
    daily_collection: str = os.getenv("SEARCH_DAILY_COLLECTION", "ai_search_daily")
    analytics_enabled: bool = _bool("SEARCH_ANALYTICS_ENABLED", True)
    # Single events are kept this long; daily totals (no personal data) stay.
    analytics_retention_days: int = _int("SEARCH_ANALYTICS_RETENTION_DAYS", 180)
    # Django -> this service (alerts, analytics). Falls back to the key that
    # job drafting already uses.
    internal_api_key: str = os.getenv("AI_INTERNAL_API_KEY", "") or os.getenv("JOB_DRAFT_API_KEY", "")
    history_max_items: int = _int("SEARCH_HISTORY_MAX_ITEMS", 20)
    history_ttl_days: int = _int("SEARCH_HISTORY_TTL_DAYS", 90)
    saved_max_items: int = _int("SAVED_SEARCH_MAX_ITEMS", 50)
    chat_max_message_chars: int = _int("CHAT_MAX_MESSAGE_CHARS", 1000)

    # --- Production hardening -------------------------------------------------
    # Comma-separated API keys. Empty = open API (backwards compatible).
    api_keys: tuple[str, ...] = field(
        default_factory=lambda: _list("AI_SEARCH_API_KEYS")
    )
    # Only trust X-User-Id when a trusted proxy/auth gateway sets it.
    trust_user_header: bool = _bool("TRUST_USER_HEADER", False)
    # Django SimpleJWT TokenVerifyView, e.g. http://127.0.0.1:8002/base/api/token/verify/
    # Empty = every chat user is a guest (no per-user conversation ownership).
    token_verify_url: str = os.getenv("HOZ_TOKEN_VERIFY_URL", "")
    token_verify_timeout_seconds: float = float(
        os.getenv("HOZ_TOKEN_VERIFY_TIMEOUT_SECONDS", "3")
    )
    # Turn types that may call the LLM. Everything else is answered by code
    # from the search results (exact, instant). Kinds: search, more, faq,
    # compare, detail, job_draft.
    chat_llm_kinds: tuple[str, ...] = field(
        default_factory=lambda: _list("CHAT_LLM_KINDS", "compare,detail,job_draft,prep")
    )
    rate_limit_chat_per_minute: int = _int("RATE_LIMIT_CHAT_PER_MINUTE", 30)
    # Server-side guest allowance (0 = off). Counted per client IP per day,
    # in memory; members with a verified token are not limited by it.
    guest_chat_turns_per_day: int = _int("GUEST_CHAT_TURNS_PER_DAY", 0)
    # Allowed browser origins for /chat/ws, comma-separated (empty = any).
    ws_allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: _list("WS_ALLOWED_ORIGINS")
    )
    rate_limit_search_per_minute: int = _int("RATE_LIMIT_SEARCH_PER_MINUTE", 120)
    cors_allow_origins: tuple[str, ...] = field(
        default_factory=lambda: _list(
            "CORS_ALLOW_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        )
    )
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_json: bool = _bool("LOG_JSON", True)


settings = Settings()
