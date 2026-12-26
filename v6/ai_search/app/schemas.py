from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .compare import ID_PATTERN

EntityType = Literal[
    "job",
    "professional",
    "company",
    "product",
    "article",
    "event",
    "award",
    "faq",
]


class LocationFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str | None = None
    country: str | None = None


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    q: str = Field(min_length=1, max_length=300)
    entity: EntityType | None = None
    city: str | None = Field(default=None, max_length=120)
    country: str | None = Field(default=None, max_length=120)
    status: str | None = Field(default=None, max_length=80)
    is_live: bool | None = None
    limit: int = Field(default=5, ge=1, le=5)


class CompanyRef(BaseModel):
    id: Any = None
    name: str | None = None
    slug: str | None = None
    url: str | None = None


class SearchResult(BaseModel):
    """Normalized result (results.py). Every result is a real record."""

    id: str | None = None
    entity_type: str
    entity_id: str
    doc_id: str | None = None
    title: str
    slug: str | None = None
    url: str | None = None
    url_source: Literal["record", "template"] | None = None
    description: str | None = None
    snippet: str | None = None
    company: str | None = None
    company_ref: CompanyRef | None = None
    location: dict[str, Any] = Field(default_factory=dict)
    category: str | None = None
    external_url: str | None = None
    external_label: str | None = None
    image: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    match_type: str | None = None
    # "exact" | "high" | "related" from the real match signals (results.py).
    relevance: str | None = None
    score: float
    matched_by: list[str] = Field(default_factory=list)
    corrected_query: str | None = None
    # Position in the list shown to the user (compare/detail responses).
    number: int | None = None
    # Location fallback: "same_country" / "other_country" when the requested
    # city had no results (service.py). Shown on the card.
    location_scope: str | None = None


class SearchUnderstanding(BaseModel):
    intent: str = "search"
    entity: str | None = None
    entity_reason: str | None = None
    is_faq: bool = False
    facet: str | None = None
    related: str | None = None
    notes: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    city: str | None = None
    country: str | None = None
    experience: int | None = None
    level: str | None = None
    department: str | None = None
    industry: str | None = None
    category: str | None = None
    date: dict[str, Any] = Field(default_factory=dict)
    filters: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    clarification: str | None = None
    clarification_options: list[str] = Field(default_factory=list)
    corrected_keywords: list[str] = Field(default_factory=list)
    corrections: list[dict[str, Any]] = Field(default_factory=list)
    explicit_location: bool = False
    entity_source: str | None = None
    location_text: str | None = None
    strict_filters: list[str] = Field(default_factory=list)
    browse: bool = False


class SearchResponse(BaseModel):
    query: str
    corrected_query: str | None = None
    total: int
    results: list[SearchResult]
    message: str | None = None
    related_results: list[SearchResult] = Field(default_factory=list)
    facets: list[dict[str, Any]] = Field(default_factory=list)
    understanding: SearchUnderstanding | None = None


SESSION_PATTERN = r"^[A-Za-z0-9_-]{20,64}$"

Module = Literal["all", "job", "company", "product", "article", "event", "professional"]

ChatOperation = Literal[
    "more", "set_module", "set_filters", "clear_filters", "set_scope", "set_sort",
    "repeat", "run_saved", "compare",
]

Frequency = Literal["off", "instant", "daily", "weekly"]
Channel = Literal["in_app", "email", "push"]

FilterName = Literal[
    "experience", "experience_max", "salary", "salary_min", "salary_max", "employment_type",
    "job_type", "level", "department", "industry", "category", "event_type", "verified",
    "featured", "currently_working", "is_supplier", "supplier_category", "accommodation",
    "keywords", "location", "sort", "skill", "company", "company_size", "product_type",
    "condition", "posted_days", "date", "date_from", "date_to", "mentions",
]

Name = Annotated[str, Field(min_length=1, max_length=120)]
# One value, or several of which any may match.
Names = Name | Annotated[list[Name], Field(min_length=1, max_length=8)]


class ChatFilters(BaseModel):
    """Filters a client may set. Unknown names are rejected (422)."""

    model_config = ConfigDict(extra="forbid")
    experience: int | None = Field(default=None, ge=0, le=60)
    experience_max: int | None = Field(default=None, ge=0, le=60)
    salary_min: float | None = Field(default=None, ge=0, le=100_000_000)
    salary_max: float | None = Field(default=None, ge=0, le=100_000_000)
    salary_currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    employment_type: Names | None = None
    job_type: Names | None = None
    level: Literal["junior", "mid", "senior", "manager", "executive", "intern"] | None = None
    department: Names | None = None
    industry: Names | None = None
    category: Names | None = None
    supplier_category: Names | None = None
    event_type: Names | None = None
    skill: Names | None = None
    company: Names | None = None
    company_size: Names | None = None
    product_type: Names | None = None
    condition: Names | None = None
    mentions: Names | None = None
    posted_days: int | None = Field(default=None, ge=1, le=365)
    date_from: date | None = None
    date_to: date | None = None
    verified: Literal[True] | None = None
    featured: Literal[True] | None = None
    currently_working: Literal[True] | None = None
    is_supplier: Literal[True] | None = None


class ChatPlace(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str | None = Field(default=None, max_length=80)
    country: str | None = Field(default=None, max_length=80)


class ChatContext(ChatPlace):
    """Where the site believes the visitor is. Only orders results."""

    prefer_nearby: bool | None = None


ConversationId = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9_-]{8,128}$")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(default="", max_length=2000)
    conversation_id: str | None = ConversationId
    limit: int = Field(default=5, ge=1, le=5)

    # Structured fields (all optional). A request without them behaves exactly
    # as before; see ChatService.OPERATIONS for what each operation does.
    operation: ChatOperation | None = None
    module: Module | None = None
    filters: ChatFilters | None = None
    remove_filters: list[FilterName] | None = Field(default=None, max_length=20)
    scope: Literal["city", "country", "worldwide"] | None = None
    location: ChatPlace | None = None
    sort: Literal["relevance", "newest", "salary_high"] | None = None
    page_size: int | None = Field(default=None, ge=1, le=20)
    cursor: str | None = Field(default=None, max_length=200, pattern=r"^[A-Za-z0-9_-]+$")
    search_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{16}$")
    saved_id: str | None = Field(default=None, max_length=64, pattern=r"^[a-f0-9]+$")
    context: ChatContext | None = None
    # What started this turn, for analytics only.
    origin: Literal["button", "scroll", "suggestion", "quick_filter"] | None = None
    # Records to compare ("<module>:<id>"); an empty list clears the comparison.
    compare_ids: list[Annotated[str, Field(pattern=ID_PATTERN)]] | None = Field(default=None, max_length=12)
    session_id: str | None = Field(default=None, pattern=SESSION_PATTERN)

    @model_validator(mode="after")
    def _complete(self) -> "ChatRequest":
        if self.cursor and not self.operation:
            self.operation = "more"
        if not self.operation and not self.message.strip():
            raise ValueError("message is required")
        if self.operation == "set_module" and not self.module:
            raise ValueError("module is required")
        if self.operation == "set_scope" and not self.scope:
            raise ValueError("scope is required")
        if self.operation == "set_filters" and not (
            self.filters or self.remove_filters or self.location
        ):
            raise ValueError("filters are required")
        if self.operation == "compare" and self.compare_ids is None:
            raise ValueError("compare_ids are required")
        if self.operation == "run_saved" and not self.saved_id:
            raise ValueError("saved_id is required")
        if self.operation in {"more", "set_module", "set_filters", "clear_filters", "set_scope",
                              "set_sort", "repeat"} and not self.conversation_id:
            raise ValueError("conversation_id is required")
        return self

    def options(self) -> dict[str, Any]:
        """Structured fields that were sent ({} for older clients)."""
        out: dict[str, Any] = {}
        for name in (
            "operation", "module", "remove_filters", "scope", "sort", "page_size", "cursor",
            "search_id", "saved_id", "session_id", "compare_ids", "origin",
        ):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        for name in ("filters", "location", "context"):
            value = getattr(self, name)
            if value is not None:
                # JSON values: dates are kept as ISO text in the conversation.
                out[name] = value.model_dump(mode="json", exclude_none=True)
        return out


ChatAction = Literal[
    "search",
    "clarify",
    "more",
    "compare",
    "reset",
    "detail",
    "related_entity",
    "smalltalk",
    "faq",
    "facet",
    "job_draft",
    # Platform features (features.py)
    "my_jobs",
    "insight",
    "rfq",
    "prep",
    "job_alert",
    "language",
    "similar",
]


class ResultReference(BaseModel):
    number: int
    key: str
    entity_type: str | None = None
    entity_id: str | None = None
    title: str | None = None
    url: str | None = None
    related: bool = False


class Comparison(BaseModel):
    entity: str | None = None
    ids: list[str] = Field(default_factory=list)
    max_items: int | None = None
    fields: list[dict[str, Any]] = Field(default_factory=list)
    items: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    # One statement per criterion, never an overall winner.
    highlights: list[dict[str, Any]] = Field(default_factory=list)
    recommendation: dict[str, Any] | None = None


class AnswerSection(BaseModel):
    title: str
    description: str = ""
    bullets: list[str] = Field(default_factory=list)


class AnswerPresentation(BaseModel):
    format: Literal[
        "paragraph",
        "bullets",
        "numbered",
        "sections",
        "comparison",
    ] = "paragraph"
    sections: list[AnswerSection] = Field(default_factory=list)


class ResultGroup(BaseModel):
    module: str
    label: str
    total: int = 0
    total_is_minimum: bool = False
    results: list[SearchResult] = Field(default_factory=list)


class ChatResponse(BaseModel):
    conversation_id: str
    action: ChatAction
    answer: str
    # Total records matching the search criteria, independent of the visible
    # result page (normally top 5).
    total: int = 0
    answer_presentation: AnswerPresentation = Field(default_factory=AnswerPresentation)
    results: list[SearchResult] = Field(default_factory=list)
    related_results: list[SearchResult] = Field(default_factory=list)
    message: str | None = None
    understanding: SearchUnderstanding | dict[str, Any] | None = None
    state: dict[str, Any] = Field(default_factory=dict)
    references: list[ResultReference] = Field(default_factory=list)
    comparison: Comparison | None = None
    # A name that fits several records: the user picks which one is meant.
    comparison_choices: dict[str, Any] | None = None
    detail: dict[str, Any] | None = None
    suggestions: list[str] = Field(default_factory=list)
    facets: list[dict[str, Any]] = Field(default_factory=list)
    llm: dict[str, Any] | None = None
    # Present for action == "job_draft": free-text field values for the
    # Post Job form. Never saved as a job by this service.
    job_draft: dict[str, str] | None = None
    # Platform features: links to real pages, an alert offer the member can
    # create, a quotation draft, a similar open job, and the related-list label.
    actions: list[dict[str, Any]] | None = None
    job_alert: dict[str, Any] | None = None
    enquiry_draft: dict[str, Any] | None = None
    duplicate_job: dict[str, Any] | None = None
    related_label: str | None = None
    profile_match: dict[str, Any] | None = None
    translated_query: dict[str, Any] | None = None
    request_id: str | None = None
    # Search state for clients that page, filter and switch modules
    # (presentation.py builds these; no LLM involved).
    message_id: str | None = None
    intent: str | None = None
    module: str | None = None
    original_query: str | None = None
    understood_query: str | None = None
    search_id: str | None = None
    location_context: dict[str, Any] | None = None
    pagination: dict[str, Any] | None = None
    applied_filters: list[dict[str, Any]] | None = None
    filter_options: list[dict[str, Any]] | None = None
    sort: str | None = None
    sort_options: list[dict[str, str]] | None = None
    groups: list[ResultGroup] | None = None
    suggested_actions: list[dict[str, Any]] | None = None
    # One-click refinements that some, not all, of these records satisfy.
    quick_filters: list[dict[str, Any]] | None = None
    suggested_questions: list[str] | None = None
    sources: list[dict[str, Any]] | None = None


class SaveSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(max_length=128, pattern=r"^[A-Za-z0-9_-]{8,128}$")
    search_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{16}$")
    title: str | None = Field(default=None, max_length=120)
    frequency: Frequency | None = None
    channels: list[Channel] | None = Field(default=None, max_length=3)
    # Store this search in place of an existing one ("edit").
    replace_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class UpdateSavedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=120)
    frequency: Frequency | None = None
    channels: list[Channel] | None = Field(default=None, max_length=3)
    active: bool | None = None


class PreferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["dismiss", "remove_interest", "clear", "reset", "on", "off"]
    value: str | None = Field(default=None, min_length=1, max_length=160)

    @model_validator(mode="after")
    def _value(self) -> "PreferenceRequest":
        if self.action in {"dismiss", "remove_interest"} and not self.value:
            raise ValueError("value is required")
        return self


class ClientEvent(BaseModel):
    """What only the browser sees. Everything else is recorded by the service."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["result_clicked", "result_opened", "search_abandoned"]
    conversation_id: str | None = ConversationId
    search_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{16}$")
    entity_id: str | None = Field(default=None, pattern=ID_PATTERN)
    module: Module | None = None
    position: int | None = Field(default=None, ge=1, le=1000)


class EventsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[ClientEvent] = Field(min_length=1, max_length=20)
    session_id: str | None = Field(default=None, pattern=SESSION_PATTERN)
    context: ChatContext | None = None


class AlertResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alert_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    delivery_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    status: Literal["sent", "skipped", "gone", "failed"]
    error: str | None = Field(default=None, max_length=200)


class AlertResults(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[AlertResult] = Field(min_length=1, max_length=200)


class ConversationView(BaseModel):
    conversation_id: str
    state: dict[str, Any] = Field(default_factory=dict)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    updated_at: Any = None
