from __future__ import annotations

import copy
import re
import time
from functools import partial
from collections import OrderedDict
from datetime import datetime
from typing import Any

from . import filters as filter_rules, parallel, schema_map
from .config import settings
from .evidence import EVIDENCE_KEYS, all_values, hides_employer, pay_range, satisfies_strict
from .llm import OllamaQueryInterpreter
from .normalization import canonical_entity, normalize, tokens
from .observability import timed
from .query_understanding import (
    CITY_COUNTRY,
    LEVELS,
    SearchPlan,
    clarification_for,
    understand,
)
from .ranking import score_document
from .repository import HARD_CONCEPT_KEYS, SearchDocumentsRepository
from .repository import _parse_date as parse_date
from .repository import _singular
from .results import relevance, result_payload
from .typo import correct_tokens
from .vector import SemanticVectorIndex

ENTITY_TYPES = {
    "job",
    "professional",
    "company",
    "product",
    "article",
    "event",
    "award",
    "faq",
}

COUNTRY_FALLBACK_MESSAGE = (
    "Sorry, we couldn't find any results in this location. "
    "Would you like to explore other available results in your country?"
)
OTHER_COUNTRIES_MESSAGE = (
    "Sorry, we couldn't find any results in {place}. "
    "Here are results from other locations; each one shows where it is."
)

NO_EXACT_MESSAGE = (
    "I couldn't find an exact match for your requested filters. "
    "Here are some related results you can check."
)


def result_key(entity_type: Any, entity_id: Any) -> str:
    return f"{entity_type}:{entity_id}"


class SearchService:
    MAX_RESULTS = 5
    VOCAB_CACHE_MAX = 5000
    VOCAB_CACHE_TTL_SECONDS = 600.0

    def __init__(
        self,
        repository: SearchDocumentsRepository,
        fuzzy_threshold: int = 82,
        llm: OllamaQueryInterpreter | None = None,
        semantic: SemanticVectorIndex | None = None,
    ):
        self.repository = repository
        self.fuzzy_threshold = fuzzy_threshold
        # Bounded, per-token vocabulary cache. The previous implementation
        # accumulated every suggestion from every request into one ever-growing
        # list, so corrections depended on unrelated traffic and memory grew
        # without limit.
        self._token_vocab: OrderedDict[str, tuple[float, list[str]]] = OrderedDict()
        self._full_vocabulary: list[str] | None = None
        self.llm = llm or OllamaQueryInterpreter()
        self.semantic = semantic or SemanticVectorIndex()

    # ------------------------------------------------------------------
    # Vocabulary for typo correction
    # ------------------------------------------------------------------

    def _get_vocabulary(self, query_tokens: list[str] | None = None) -> list[str]:
        suggest = getattr(self.repository, "suggest_vocabulary", None)
        if callable(suggest):
            values: set[str] = set()
            now = time.monotonic()
            for token in query_tokens or []:
                cached = self._token_vocab.get(token)
                if cached is None or now - cached[0] > self.VOCAB_CACHE_TTL_SECONDS:
                    try:
                        terms = list(suggest(token))
                    except Exception:
                        terms = []
                    self._token_vocab[token] = (now, terms)
                    while len(self._token_vocab) > self.VOCAB_CACHE_MAX:
                        self._token_vocab.popitem(last=False)
                else:
                    self._token_vocab.move_to_end(token)
                    terms = cached[1]
                values.update(terms)
            return sorted(values)

        # Repositories without per-token suggestions expose a bounded
        # vocabulary; load it once.
        full = getattr(self.repository, "vocabulary", None)
        if callable(full):
            if self._full_vocabulary is None:
                try:
                    self._full_vocabulary = sorted({str(v) for v in full()})
                except Exception:
                    self._full_vocabulary = []
            return self._full_vocabulary
        return []

    def invalidate_vocabulary(self) -> None:
        self._token_vocab.clear()
        self._full_vocabulary = None

    # ------------------------------------------------------------------
    # Result payload (normalized contract: results.py)
    # ------------------------------------------------------------------

    @staticmethod
    def doc_entity_id(doc: dict) -> str:
        return str((doc.get("source") or {}).get("object_id") or doc.get("_id") or "")

    @classmethod
    def doc_keys(cls, doc: dict) -> set[str]:
        entity_id = cls.doc_entity_id(doc)
        return {
            entity_id,
            result_key(doc.get("entity_type") or "", entity_id),
            str(doc.get("_id") or ""),
        } - {""}

    @staticmethod
    def _result_payload(
        doc: dict, score: float, matched: list[str], corrected_query: str | None = None
    ) -> dict:
        return result_payload(doc, score, matched, corrected_query)

    # ------------------------------------------------------------------
    # Hard filters
    # ------------------------------------------------------------------

    def _hard_filter_docs(
        self,
        docs: list[dict],
        plan: SearchPlan,
        status: str | None,
        is_live: bool | None,
        structured: dict,
    ) -> list[dict]:
        """
        Final authoritative filter applied after every retrieval path.

        This is intentionally performed after lexical, fallback and semantic
        retrieval so no candidate can bypass explicit user constraints.
        """
        return [
            doc
            for doc in docs
            if self._document_matches_filters(
                doc,
                entity=plan.entity,
                city=plan.city,
                country=plan.country,
                status=status,
                is_live=is_live,
                structured=structured,
                date_from=plan.date_from,
                date_to=plan.date_to,
            )
        ]

    @classmethod
    def _document_matches_filters(
        cls,
        doc: dict,
        *,
        entity: str | None,
        city: str | None,
        country: str | None,
        status: str | None,
        is_live: bool | None,
        structured: dict | None = None,
        date_from=None,
        date_to=None,
    ) -> bool:
        """Delegate the authoritative document-level filter to the repository."""
        return SearchDocumentsRepository._document_matches_filters(
            doc,
            entity=entity,
            city=city,
            country=country,
            status=status,
            is_live=is_live,
            structured=structured,
            date_from=date_from,
            date_to=date_to,
        )

    # ------------------------------------------------------------------
    # Phase 2: understanding
    # ------------------------------------------------------------------

    def plan_query(
        self,
        original: str,
        *,
        entity: str | None = None,
        city: str | None = None,
        country: str | None = None,
    ) -> SearchPlan:
        """Deterministic understanding first; Ollama only for ambiguous text."""
        plan = understand(original)
        deterministic_plan = understand(original)
        if entity:
            plan.entity = canonical_entity(entity)
        if city:
            plan.city = city
        if country:
            plan.country = country

        # Ollama is a fallback, not the default path. Simple/clear searches
        # never need an LLM request.
        if plan.confidence < 0.65 or (
            plan.entity and not plan.keywords and not plan.category
        ):
            plan = self.llm.interpret(original, plan)

        # Deterministic extraction is authoritative, and explicit API/chat
        # context is authoritative over the current query. This prevents a
        # role word such as "chef" from silently switching a job search into a
        # professional search.
        if entity:
            plan.entity = canonical_entity(entity)
            plan.entity_source = (
                deterministic_plan.entity_source
                if deterministic_plan.entity == plan.entity
                else "api"
            )
        elif deterministic_plan.entity:
            plan.entity = deterministic_plan.entity
            plan.entity_source = deterministic_plan.entity_source
        elif plan.entity:
            # Entity supplied only by the LLM fallback: usable for retrieval
            # but never enough to demand clarification.
            plan.entity_source = "llm"

        if city:
            plan.city = city
        elif deterministic_plan.city:
            plan.city = deterministic_plan.city

        if country:
            plan.country = country
        elif deterministic_plan.country:
            plan.country = deterministic_plan.country

        if entity or city or country:
            plan.explicit_location = bool(plan.explicit_location or city or country)
        if deterministic_plan.experience is not None:
            plan.experience = deterministic_plan.experience
        if deterministic_plan.level:
            plan.level = deterministic_plan.level
        if deterministic_plan.department:
            plan.department = deterministic_plan.department
        if deterministic_plan.industry:
            plan.industry = deterministic_plan.industry
        if deterministic_plan.category:
            plan.category = deterministic_plan.category
        plan.filters = dict(deterministic_plan.filters)
        plan.date_from, plan.date_to = (
            deterministic_plan.date_from,
            deterministic_plan.date_to,
        )
        return plan

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        *,
        query: str,
        entity: str | None = None,
        city: str | None = None,
        country: str | None = None,
        status: str | None = None,
        is_live: bool | None = None,
        limit: int = 5,
        structured_filters: dict | None = None,
        exclude_ids: list[str] | None = None,
    ) -> dict:
        original = " ".join(query.strip().split())
        if not original:
            return {
                "query": original,
                "corrected_query": None,
                "total": 0,
                "results": [],
            }

        plan = self.plan_query(original, entity=entity, city=city, country=country)
        return self.execute_plan(
            plan,
            original=original,
            status=status,
            is_live=is_live,
            limit=limit,
            structured_filters=structured_filters,
            exclude_ids=exclude_ids,
            clarify=True,
        )

    # ------------------------------------------------------------------
    # Pages (chat): same engine, any depth, no repeats
    # ------------------------------------------------------------------

    def execute_page(
        self,
        plan: SearchPlan,
        *,
        original: str = "",
        limit: int = 10,
        exclude_ids: list[str] | None = None,
        preference: dict[str, Any] | None = None,
        sort: str | None = None,
        counts: bool = True,
        fallback: bool = True,
    ) -> dict:
        """One page of a search, continuing after ``exclude_ids``.

        The candidate window follows the paging depth, so page 30 is ranked
        by the same rules as page 1. ``has_more`` is only true when another
        page really exists (or may exist beyond the window).
        """
        excluded = len(exclude_ids or [])
        maximum = settings.search_window_max
        window = min(settings.search_window + excluded, maximum)
        while True:
            result = self.execute_plan(
                copy.deepcopy(plan),
                original=original,
                limit=limit,
                exclude_ids=exclude_ids,
                clarify=False,
                window=window,
                preference=preference,
                sort=sort,
                max_limit=settings.chat_page_size_max,
                counts=counts,
                fallback=fallback,
            )
            saturated = bool(result.pop("saturated", False))
            enough = len(result.get("results") or []) >= limit
            if enough or not saturated or window >= maximum:
                break
            window = min(window * 3, maximum)
        result["has_more"] = enough and (
            not result.get("exhausted", True) or (saturated and window < maximum)
        )
        return result

    def payloads_for(self, docs: list[dict], plan: SearchPlan) -> list[dict]:
        """Result payloads for known records, in the given order, with the
        same match signals the search would give them."""
        words = " ".join(plan.keywords)
        ranked = self._rank(docs, plan, words, list(plan.keywords), {}, not words)
        by_id = {str(doc.get("_id")): (score, matched) for score, doc, matched in ranked}
        return [
            self._result_payload(doc, *by_id[str(doc.get("_id"))]) for doc in docs
        ]

    @staticmethod
    def _evidence_filters(plan: SearchPlan, structured: dict, strict: set[str]) -> dict:
        """Required experience/salary as checks on what the record says."""
        out: dict[str, Any] = {}
        if strict & {"experience", "experience_max"}:
            prefix = {"professional": "career", "job": "required"}.get(plan.entity or "")
            if prefix:
                if plan.experience is not None:
                    out[f"{prefix}_min"] = plan.experience
                if structured.get("experience_max") is not None:
                    out[f"{prefix}_max"] = structured["experience_max"]
        if strict & {"salary_min", "salary_max"} and plan.entity == "job":
            for key, target in (
                ("salary_min", "pay_min"),
                ("salary_max", "pay_max"),
                ("salary_currency", "pay_currency"),
            ):
                if structured.get(key) is not None:
                    out[target] = structured[key]
        return out

    # ------------------------------------------------------------------
    # Phase 1 retrieval + ranking for an already-understood plan
    # ------------------------------------------------------------------

    def execute_plan(
        self,
        plan: SearchPlan,
        *,
        original: str = "",
        status: str | None = None,
        is_live: bool | None = None,
        limit: int = 5,
        structured_filters: dict | None = None,
        exclude_ids: list[str] | None = None,
        clarify: bool = True,
        window: int = 100,
        preference: dict[str, Any] | None = None,
        sort: str | None = None,
        max_limit: int | None = None,
        counts: bool = True,
        fallback: bool = True,
    ) -> dict:
        with timed("search_ms"):
            return self._execute_plan(
                plan,
                original=original,
                status=status,
                is_live=is_live,
                limit=limit,
                structured_filters=structured_filters,
                exclude_ids=exclude_ids,
                clarify=clarify,
                window=window,
                preference=preference,
                sort=sort,
                max_limit=max_limit or self.MAX_RESULTS,
                counts=counts,
                fallback=fallback,
            )

    def _execute_plan(
        self,
        plan: SearchPlan,
        *,
        original: str,
        status: str | None,
        is_live: bool | None,
        limit: int,
        structured_filters: dict | None,
        exclude_ids: list[str] | None,
        clarify: bool,
        window: int,
        preference: dict[str, Any] | None,
        sort: str | None,
        max_limit: int,
        counts: bool,
        fallback: bool,
    ) -> dict:
        original = original or " ".join(plan.keywords)
        clarification = clarification_for(plan) if clarify else None
        understanding = plan.as_dict()
        understanding["clarification"] = clarification

        empty = {
            "query": original,
            "corrected_query": None,
            "total": 0,
            "results": [],
            "message": None,
            "related_results": [],
            "understanding": understanding,
        }
        if clarification:
            return empty

        notes: list[str] = []
        if plan.intent == "facet" and plan.facet:
            return self._facet(plan, understanding)
        if plan.related == "companies_hiring":
            return self._companies_hiring(
                plan, understanding, status=status, is_live=is_live, limit=limit,
                exclude_ids=exclude_ids, preference=preference,
                max_limit=max_limit if max_limit > self.MAX_RESULTS else None,
            )
        if plan.entity == "faq" and (
            plan.city or plan.country or plan.explicit_location
        ):
            # FAQ records carry no location (migrate_faqs.py).
            plan.city = plan.country = plan.location_text = None
            plan.explicit_location = False
            notes.append("FAQs have no location; location ignored")
        elif (
            plan.city
            and plan.entity
            and not schema_map.location_paths(plan.entity, "city")
        ):
            # Articles store countries only: use the city's country.
            country = CITY_COUNTRY.get(plan.city)
            notes.append(
                f"{plan.entity} records have no city field; searched by country {country}"
                if country
                else f"{plan.entity} records have no city field; city ignored"
            )
            plan.city, plan.country = None, country or plan.country

        # Search terms: user keywords, else the extracted topic (department /
        # industry / category, e.g. "restaurant suppliers"), else - when the
        # request is purely structural ("events in Dubai") - browse by filters.
        # A topic the user *required* ("only Hotels & Resorts") is a filter on
        # the record's own field, not search text.
        required = set(plan.strict_filters)
        required_fields = {
            key: value
            for key, value in (
                ("department", plan.department),
                ("industry", plan.industry),
                ("category", plan.category),
            )
            if key in required and value and schema_map.filter_paths(plan.entity, key)
        }
        topic_tokens: list[str] = []
        for key, value in (
            ("department", plan.department),
            ("industry", plan.industry),
            ("category", plan.category),
        ):
            if value and key not in required_fields:
                topic_tokens.extend(tokens(str(value)))
        search_tokens = list(dict.fromkeys(plan.keywords))
        if plan.location_text and not plan.city and not plan.country:
            # An unknown place ("Antarctica") is a location constraint, not a
            # topic: it must not be required in related-result retrieval.
            place_tokens = set(tokens(plan.location_text))
            search_tokens = [t for t in search_tokens if t not in place_tokens]
        browse_mode = False
        if not search_tokens:
            if topic_tokens:
                search_tokens = list(dict.fromkeys(topic_tokens))
            elif plan.entity or plan.city or plan.country:
                browse_mode = True
            else:
                search_tokens = tokens(original)
        if not search_tokens and not browse_mode:
            return empty

        changes: list[dict] = []
        corrected_tokens = list(search_tokens)
        if search_tokens:
            # Typo correction applies to the actual search terms, not control
            # words such as "jobs", "in", "Dubai", etc.
            vocabulary = self._get_vocabulary(search_tokens)
            corrected_tokens, changes = correct_tokens(
                search_tokens,
                vocabulary,
                threshold=self.fuzzy_threshold,
            )

            # A typo-corrected level is a structured signal, not just a
            # keyword. Example: "excutive chef" -> level="executive".
            level_values = {
                level: {level, *(v.casefold() for v in values if " " not in v)}
                for level, values in LEVELS.items()
            }
            if not plan.level:
                for token in corrected_tokens:
                    token_low = token.casefold()
                    for level, values in level_values.items():
                        if token_low in values:
                            plan.level = level
                            break
                    if plan.level:
                        break

            # Keep explicit level + role queries in natural order for retrieval.
            # "excutive chef" should become "executive chef", not "chef executive".
            if plan.level and plan.level in {t.casefold() for t in corrected_tokens}:
                corrected_tokens = [
                    plan.level,
                    *[t for t in corrected_tokens if t.casefold() != plan.level],
                ]
        corrected_query = " ".join(corrected_tokens).strip()
        effective_query = corrected_query or " ".join(search_tokens)

        # Department/industry/category add context when they are explicitly
        # present in indexed text. Level/experience stay ranking signals.
        retrieval_terms = list(corrected_tokens if changes else search_tokens)
        if not browse_mode:
            retrieval_terms.extend(topic_tokens)
        retrieval_terms = list(dict.fromkeys(retrieval_terms))
        retrieval_query = " ".join(retrieval_terms).strip() or effective_query

        canonical_entity_name = canonical_entity(plan.entity)
        if canonical_entity_name in ENTITY_TYPES:
            plan.entity = canonical_entity_name

        # Explicit filter expressions (salary, employment type, accommodation,
        # ...) are hard constraints; semantic concepts (level, department,
        # industry, experience, category) remain ranking signals unless the
        # user explicitly required them (plan.strict_filters).
        structured = dict(plan.filters)
        if structured_filters:
            structured.update(structured_filters)
            plan.filters = dict(structured)

        strict = set(plan.strict_filters)
        if structured.get("accommodation") is True:
            strict.add("accommodation")
        evidence_filters = {**structured, "level": plan.level}
        structured.update(required_fields)
        structured.update(self._evidence_filters(plan, structured, strict))
        # Never dropped silently: a required filter without matches gives an
        # honest "no exact match", not unfiltered results.
        firm_keys = HARD_CONCEPT_KEYS | EVIDENCE_KEYS | set(required_fields) | strict

        limit = min(max(int(limit), 1), max_limit)
        excluded = {str(value) for value in (exclude_ids or []) if str(value).strip()}

        def is_excluded(doc: dict) -> bool:
            return bool(excluded and self.doc_keys(doc) & excluded)

        # An explicit but unrecognized location is still a hard location
        # constraint. We must never silently broaden it to a global search.
        # Example: "chef jobs in Antarctica" has zero exact results unless an
        # indexed document actually carries Antarctica as its location.
        unknown_explicit_location = (
            plan.explicit_location and not plan.city and not plan.country
        )

        docs: list[dict] = []
        semantic_scores: dict[str, float] = {}

        saturated = False
        extra_args: dict[str, Any] = {"sort": sort} if sort == "newest" else {}

        def repo_search(
            query_text: str, *, city, country, structured_: dict, limit_: int = window
        ) -> list[dict]:
            if browse_mode:
                return self.repository.browse(
                    entity=plan.entity,
                    city=city,
                    country=country,
                    status=status,
                    is_live=is_live,
                    limit=limit_,
                    structured=structured_,
                    date_from=plan.date_from,
                    date_to=plan.date_to,
                )
            return self.repository.search(
                query_text,
                entity=plan.entity,
                city=city,
                country=country,
                status=status,
                is_live=is_live,
                limit=limit_,
                structured=structured_,
                date_from=plan.date_from,
                date_to=plan.date_to,
                **extra_args,
            )

        near = self._usable_preference(plan, preference)

        if not unknown_explicit_location:
            # Nobody named a place: also read the visitor's own city and
            # country, so nearby records are candidates even when thousands of
            # records match worldwide. _rank decides the order.
            scopes = [(plan.city, plan.country), *(near["scopes"] if near else ())]
            docs, *nearby = parallel.reads(
                [
                    partial(
                        repo_search, retrieval_query, city=c, country=n, structured_=structured
                    )
                    for c, n in scopes
                ]
            )
            saturated = any(len(rows) >= window for rows in (docs, *nearby))
            seen = {str(d.get("_id")) for d in docs}
            for rows in nearby:
                docs.extend(d for d in rows if str(d.get("_id")) not in seen)
                seen |= {str(d.get("_id")) for d in rows}

            # Descriptive structured filters stay soft when the schema cannot
            # express them; schema concepts (supplier, supplier industry,
            # supplier category) define WHAT is searched and are never dropped.
            concept_filters = {
                k: v for k, v in structured.items() if k in firm_keys
            }
            if not docs and set(structured) - set(concept_filters):
                docs = repo_search(
                    retrieval_query,
                    city=plan.city,
                    country=plan.country,
                    structured_=concept_filters,
                )

            if not browse_mode:
                with timed("vector_ms"):
                    for doc_id, semantic_score in self.semantic.search(
                        effective_query, limit=50
                    ):
                        semantic_scores[doc_id] = semantic_score

            if semantic_scores:
                semantic_docs = self.repository.fetch_by_ids(list(semantic_scores))
                semantic_docs = [
                    d
                    for d in semantic_docs
                    if self.repository._document_matches_filters(
                        d,
                        entity=plan.entity,
                        city=plan.city,
                        country=plan.country,
                        status=status,
                        is_live=is_live,
                        structured=structured,
                        date_from=plan.date_from,
                        date_to=plan.date_to,
                    )
                ]
                seen = {str(d.get("_id")) for d in docs}
                docs.extend(d for d in semantic_docs if str(d.get("_id")) not in seen)

            # If a typo correction occurred, search the original keyword phrase
            # too so correction can never hide an exact MongoDB match.
            if changes and corrected_query != " ".join(search_tokens):
                original_docs = repo_search(
                    " ".join(search_tokens),
                    city=plan.city,
                    country=plan.country,
                    structured_=structured,
                )
                seen = {str(d.get("_id")) for d in docs}
                docs.extend(d for d in original_docs if str(d.get("_id")) not in seen)

        # Final authoritative guard: every candidate source (lexical,
        # semantic, fallback) must satisfy the same hard constraints.
        docs = self._hard_filter_docs(docs, plan, status, is_live, structured)
        docs = [doc for doc in docs if not is_excluded(doc)]

        ranked = self._rank(
            docs, plan, retrieval_query, corrected_tokens, semantic_scores, browse_mode,
            near=near, sort=sort,
        )

        # Strict (user-required) constraints need positive evidence on the
        # record itself. Candidates without evidence are never presented as
        # exact matches; they are offered as clearly-labelled related results.
        exact: list[tuple[float, dict, list[str]]] = []
        unverified: list[tuple[float, dict, list[str]]] = []
        for item in ranked:
            if strict and not satisfies_strict(item[1], evidence_filters, strict):
                unverified.append(item)
            elif plan.entity == "faq" and not self._faq_answers(item[1], search_tokens):
                # An FAQ is an exact answer only when its question covers the
                # user's question; otherwise it is merely related.
                unverified.append(item)
            else:
                exact.append(item)

        correction = corrected_query if changes else None
        results = [
            self._result_payload(doc, score, matched, correction)
            for score, doc, matched in exact[:limit]
        ]

        related_results: list[dict] = []
        related_label = None
        location_fallback: dict[str, Any] | None = None
        if not results and fallback:
            related_ranked: list[tuple[float, dict, list[str]]] = list(unverified)
            relaxed_structured = {
                k: v for k, v in structured.items() if k in HARD_CONCEPT_KEYS
            }

            def rank_relaxed(docs_: list[dict]) -> list[tuple[float, dict, list[str]]]:
                ranked_: list[tuple[float, dict, list[str]]] = []
                for doc in docs_:
                    if is_excluded(doc):
                        continue
                    score, matched = score_document(
                        doc, retrieval_query, float(doc.get("text_score") or 0.0)
                    )
                    ranked_.append((score, doc, matched))
                ranked_.sort(key=lambda item: (-item[0], str(item[1].get("_id"))))
                return ranked_

            # Required filters removed everything: same place, without them.
            if not related_ranked and not unknown_explicit_location and set(structured) & (
                firm_keys - HARD_CONCEPT_KEYS
            ):
                related_ranked = rank_relaxed(
                    repo_search(
                        effective_query,
                        city=plan.city,
                        country=plan.country,
                        structured_=relaxed_structured,
                    )
                )

            # Nothing in the requested city: same country first (clearly
            # labelled), then other countries. Never mixed with each other.
            # Only on a first page: after "show more" the city did have
            # results, they have just all been shown.
            if not related_ranked and plan.city and not excluded:
                fallback_country = (
                    plan.country
                    or CITY_COUNTRY.get(plan.city)
                    or self.repository.country_of_city(plan.city)
                )
                if fallback_country:
                    in_country = rank_relaxed(
                        repo_search(
                            effective_query,
                            city=None,
                            country=fallback_country,
                            structured_=relaxed_structured,
                            limit_=50,
                        )
                    )
                    if in_country:
                        related_ranked = in_country
                        location_fallback = {
                            "scope": "country",
                            "city": plan.city,
                            "country": fallback_country,
                        }
                if not related_ranked:
                    elsewhere = rank_relaxed(
                        repo_search(
                            effective_query,
                            city=None,
                            country=None,
                            structured_=relaxed_structured,
                            limit_=50,
                        )
                    )
                    if elsewhere:
                        related_ranked = elsewhere
                        location_fallback = {
                            "scope": "other_countries",
                            "city": plan.city,
                            "country": fallback_country,
                        }
            if not related_ranked and (
                plan.city
                or plan.country
                or plan.explicit_location
                or structured
                or strict
            ):
                # Exact constraints are authoritative. Do a separate relaxed
                # search for helpful alternatives rather than silently
                # returning wrong-location documents as exact matches.
                relaxed = repo_search(
                    effective_query,
                    city=None,
                    country=None,
                    structured_={
                        k: v for k, v in structured.items() if k in HARD_CONCEPT_KEYS
                    },
                    limit_=50,
                )
                relaxed = [doc for doc in relaxed if not is_excluded(doc)]
                for doc in relaxed:
                    score, matched = score_document(
                        doc, retrieval_query, float(doc.get("text_score") or 0.0)
                    )
                    related_ranked.append((score, doc, matched))
                related_ranked.sort(
                    key=lambda item: (-item[0], str(item[1].get("_id")))
                )
            related_results = [
                self._result_payload(
                    doc,
                    score,
                    list(dict.fromkeys(matched + ["related_result"])),
                    correction,
                )
                for score, doc, matched in related_ranked[:limit]
            ]
            if related_results and location_fallback:
                tag = "same_country" if location_fallback["scope"] == "country" else "other_country"
                for item in related_results:
                    item["matched_by"] = list(dict.fromkeys([*(item.get("matched_by") or []), tag]))
                    item["location_scope"] = tag
                related_label = (
                    COUNTRY_FALLBACK_MESSAGE
                    if location_fallback["scope"] == "country"
                    else OTHER_COUNTRIES_MESSAGE.format(
                        place=location_fallback["city"]
                        + (f" or elsewhere in {location_fallback['country']}" if location_fallback.get("country") else "")
                    )
                )
            elif related_results:
                related_label = NO_EXACT_MESSAGE

        understanding["keywords"] = search_tokens
        understanding["corrected_keywords"] = corrected_tokens
        understanding["corrections"] = changes
        understanding["level"] = plan.level
        understanding["explicit_location"] = plan.explicit_location
        understanding["strict_filters"] = sorted(strict)
        understanding["browse"] = browse_mode
        understanding["notes"] = notes
        understanding["location_fallback"] = location_fallback

        # `results` is the ranked page (normally top 5). `total` is the
        # authoritative lexical match count, independent of the page limit.
        # This lets the assistant distinguish "240 matches" from "top 5".
        count_args: dict[str, Any] = {
            "entity": plan.entity,
            "status": status,
            "is_live": is_live,
            "structured": structured,
            "date_from": plan.date_from,
            "date_to": plan.date_to,
        }
        total_matches, count_exact, broad_total = 0, True, 0
        location_counts: dict[str, int] | None = None
        count_records = getattr(self.repository, "count_records", None)
        if counts and not unknown_explicit_location:
            if callable(count_records):
                if strict & {"level", "accommodation"}:
                    count_args["predicate"] = lambda doc: satisfies_strict(
                        doc, evidence_filters, strict
                    )
                places = [("total", (plan.city, plan.country))]
                wider = (preference or {}).get("wider") if plan.city else None
                if near:
                    places += list(zip(near["names"], near["scopes"]))
                elif wider and schema_map.location_paths(plan.entity, "country"):
                    places.append(("country", (None, wider)))
                counted = parallel.reads(
                    [
                        partial(count_records, retrieval_query, city=c, country=n, **count_args)
                        for _, (c, n) in places
                    ]
                )
                total_matches, count_exact = counted[0]
                if len(places) > 1 and (total_matches or not near):
                    location_counts = {
                        name: value[0] for (name, _), value in zip(places, counted)
                    }
                    if not near:
                        location_counts["city"] = location_counts.pop("total")
                count_args.pop("predicate", None)
            if not browse_mode and not total_matches:
                # No record has every word: count those with some of them.
                broad_total = self.repository.count_search_matches(
                    retrieval_query, city=plan.city, country=plan.country, **count_args
                )
        partial_only = not total_matches and bool(broad_total)
        if not total_matches:
            total_matches = broad_total
        if not total_matches and results:
            total_matches = len(results)

        return {
            "query": original,
            "corrected_query": correction,
            "total": total_matches,
            "results": results,
            "message": related_label,
            "related_results": related_results,
            "understanding": understanding,
            "exhausted": len(exact) <= limit,
            "saturated": saturated,
            # True when no record contains every search term: the results are
            # the closest partial matches and must be described that way.
            "partial_only": partial_only and not browse_mode and bool(results),
            "total_is_minimum": not count_exact,
            "location_counts": location_counts,
        }

    def _usable_preference(
        self, plan: SearchPlan, preference: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """The visitor's place as (city, country) scopes this module can rank by."""
        if not preference or plan.explicit_location or plan.city or plan.country:
            return None
        if not plan.entity or plan.entity == "faq":
            return None
        city = preference.get("city") if schema_map.location_paths(plan.entity, "city") else None
        country = (
            preference.get("country") if schema_map.location_paths(plan.entity, "country") else None
        )
        scopes, names = [], []
        if city:
            scopes.append((city, None))
            names.append("city")
        if country:
            scopes.append((None, country))
            names.append("country")
        return {"scopes": scopes, "names": names, "city": city, "country": country} if scopes else None

    # ------------------------------------------------------------------
    # FAQ, facets and relationship queries
    # ------------------------------------------------------------------

    @staticmethod
    def _faq_answers(doc: dict, query_tokens: list[str]) -> bool:
        """True when the FAQ question/aliases/keywords cover the question."""
        from .dialogue import singular

        wanted = {singular(t) for t in query_tokens if len(t) > 2}
        if not wanted:
            return False
        text = " ".join(
            str(v)
            for v in [
                doc.get("question"),
                *(doc.get("search_aliases") or []),
                *(doc.get("search_keywords") or []),
            ]
            if isinstance(v, str)
        )
        have = {singular(t) for t in tokens(text)}
        covered = len(wanted & have) / len(wanted)
        return covered >= 0.6

    def _facet(self, plan: SearchPlan, understanding: dict) -> dict:
        """Distinct values of a concept stored inside documents (DB-backed)."""
        entity, path, match = schema_map.FACETS[plan.facet]
        extra: dict = dict(match)
        for key, value in (plan.filters or {}).items():
            if key in HARD_CONCEPT_KEYS and key != "supplier_category":
                for fpath in schema_map.filter_paths(entity, key):
                    extra[fpath] = value
        values = self.repository.facet_values(
            entity=entity,
            path=path,
            extra=extra,
            city=plan.city,
            country=plan.country,
            limit=25,
        )
        understanding["facet"] = plan.facet
        understanding["facet_path"] = path
        return {
            "query": plan.original_query,
            "corrected_query": None,
            "total": 0,
            "results": [],
            "related_results": [],
            "facets": values,
            "message": None,
            "understanding": understanding,
            "exhausted": True,
        }

    def _companies_hiring(
        self, plan: SearchPlan, understanding: dict, *, status, is_live, limit: int,
        exclude_ids: list[str] | None = None, max_limit: int | None = None,
        preference: dict[str, Any] | None = None,
    ) -> dict:
        """Companies behind jobs matching a role: job.company.id -> company:<id>.

        Confidential listings are skipped: naming the company would reveal who
        is behind them.
        """
        from .dialogue import normalize_keywords

        role_tokens = normalize_keywords([plan.related_role or ""]) or list(
            plan.keywords
        )
        docs = self.repository.search(
            " ".join(role_tokens),
            entity="job",
            city=plan.city,
            country=plan.country,
            status=status,
            is_live=is_live,
            limit=100,
            structured={},
        )
        job_plan = SearchPlan(
            entity="job", keywords=role_tokens, city=plan.city, country=plan.country
        )
        docs = self._hard_filter_docs(docs, job_plan, status, is_live, {})
        docs = [d for d in docs if not hides_employer(d)]
        ranked = self._rank(
            docs, job_plan, " ".join(role_tokens), role_tokens, {}, False,
            near=self._usable_preference(job_plan, preference),
        )
        if len(role_tokens) > 1:
            whole = [r for r in ranked if {"all_terms", "role_phrase_match"} & set(r[2])]
            # Newer clients get an honest empty list instead of companies that
            # hire for something else.
            ranked = whole if max_limit else whole or ranked
        hiring: dict[str, list[str]] = {}
        names: dict[str, str] = {}
        for _, doc, _ in ranked:
            company = doc.get("company") if isinstance(doc.get("company"), dict) else {}
            if company.get("id") is None:
                continue
            key = f"company:{company['id']}"
            hiring.setdefault(key, []).append(str(doc.get("title") or ""))
            names.setdefault(key, str(company.get("name") or ""))
        profiles = self.repository.fetch_by_ids(list(hiring)[:100])
        excluded = set(exclude_ids or [])
        remaining = [d for d in profiles if str(d["_id"]) not in excluded]
        size = min(max(int(limit), 1), max_limit or self.MAX_RESULTS)
        results = []
        for doc in remaining[:size]:
            payload = self._result_payload(doc, 0.0, ["hiring_match"])
            payload["metadata"]["hiring_for"] = hiring[str(doc["_id"])][:5]
            results.append(payload)
        missing = [
            names[k]
            for k in hiring
            if k not in {str(d["_id"]) for d in profiles} and names.get(k)
        ]
        understanding["related"] = "companies_hiring"
        understanding["related_role"] = role_tokens
        understanding["hiring_companies_without_profile"] = missing[:10]
        return {
            "query": plan.original_query,
            "corrected_query": None,
            "total": len(profiles) if max_limit else len(results),
            "results": results,
            "related_results": [],
            "message": None,
            "understanding": understanding,
            "exhausted": len(remaining) <= size,
        }

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------

    def _rank(
        self,
        docs: list[dict],
        plan: SearchPlan,
        retrieval_query: str,
        corrected_tokens: list[str],
        semantic_scores: dict[str, float],
        browse_mode: bool,
        *,
        near: dict[str, Any] | None = None,
        sort: str | None = None,
    ) -> list[tuple[float, dict, list[str]]]:
        ranked = []
        terms = [_singular(t) for t in tokens(retrieval_query)]
        phrase = " ".join(_singular(t) for t in plan.keywords)
        for position, doc in enumerate(docs):
            if browse_mode:
                # Browse results keep MongoDB recency order.
                # Events are ordered by when they take place (see recency).
                in_order = plan.entity != "event" and not near
                score, matched = 100.0 - (position * 0.01 if in_order else 0), ["browse"]
            else:
                score, matched = score_document(
                    doc,
                    retrieval_query,
                    float(doc.get("text_score") or 0.0),
                )
                if len(terms) > 1:
                    blob = normalize(
                        " ".join(
                            str(v)
                            for v in (doc.get("title"), doc.get("ai_search_text"))
                            if isinstance(v, str)
                        )
                    )
                    padded = f" {blob} "
                    # Whole words or word beginnings: "hr" is not in "chris".
                    if all(f" {t}" in padded for t in terms):
                        matched.append("all_terms")
                    role = normalize(
                        " ".join(
                            str(v) for path in (
                                "title", "job.roles.name", "professional.job_role.name",
                            ) for v in all_values(doc, path)
                        )
                    )
                    if len(plan.keywords) > 1 and phrase in role:
                        # The complete job title, not just all of its words.
                        score += 120
                        matched.append("role_phrase_match")
            semantic_score = semantic_scores.get(str(doc.get("_id")))
            if semantic_score is not None:
                score += max(0.0, semantic_score) * 35.0
                matched.append("semantic")
            # Small, deterministic boosts for structured constraints. These
            # never override exact lexical identity.
            if plan.city or plan.country:
                matched.append("location_filter")
                score += 12

            if (
                plan.level
                or plan.department
                or plan.industry
                or plan.experience is not None
            ):
                matched.append("structured_filter")
                score += 8

            title_text = " ".join(
                str(v or "") for v in (doc.get("title"), doc.get("short_title"))
            ).casefold()

            # Explicit role/level phrases are high-value ranking signals: an
            # exact "executive chef" title outranks a document that merely
            # mentions the level and chef somewhere in its description.
            if plan.level:
                role_terms = [
                    t.casefold() for t in corrected_tokens if t.casefold() != plan.level
                ]
                if role_terms:
                    phrase = f"{plan.level} {' '.join(role_terms[:2])}"
                    if phrase in title_text:
                        score += 45
                        matched.append("role_phrase_match")

            # Level relevance: prefer explicit level metadata/title signals.
            # Do not scan the whole description: a senior job often mentions
            # the junior roles it supervises.
            if plan.level:
                level_terms = {
                    "senior": ("senior", "sr ", "sr.", "lead", "principal"),
                    "junior": ("junior", "jr ", "jr.", "entry level", "entry-level"),
                    "mid": ("mid level", "mid-level", "midlevel", "associate"),
                    "manager": ("manager", "management", "head"),
                    "executive": ("executive", "director", "vp", "vice president"),
                    "intern": ("intern", "internship", "trainee", "graduate"),
                }
                wanted_terms = level_terms.get(plan.level, (plan.level,))

                if any(term in title_text for term in wanted_terms):
                    score += 32
                    matched.append("level_match")
                else:
                    metadata = (
                        doc.get("metadata")
                        if isinstance(doc.get("metadata"), dict)
                        else {}
                    )
                    metadata_level = str(metadata.get("job_level") or "").casefold()
                    professional = (
                        doc.get("professional")
                        if isinstance(doc.get("professional"), dict)
                        else {}
                    )
                    job_level = (
                        professional.get("job_level")
                        if isinstance(professional.get("job_level"), dict)
                        else {}
                    )
                    nested_level = str(job_level.get("name") or "").casefold()
                    if any(
                        term in metadata_level or term in nested_level
                        for term in wanted_terms
                    ):
                        score += 28
                        matched.append("level_match")

                conflicts = {
                    "senior": (
                        "junior",
                        "intern",
                        "internship",
                        "trainee",
                        "apprentice",
                    ),
                    "junior": ("senior", "lead", "principal", "executive"),
                    "mid": ("junior", "senior", "executive"),
                    "manager": ("intern", "trainee", "apprentice", "commis"),
                    "executive": ("junior", "intern", "trainee", "apprentice"),
                    "intern": ("senior", "lead", "principal", "manager", "executive"),
                }
                if any(term in title_text for term in conflicts.get(plan.level, ())):
                    score -= 24
                    matched.append("level_conflict")

            # Experience is a relevance signal when the document exposes years
            # in its searchable text; sparse documents remain eligible.
            if plan.experience is not None:
                exp_matches = re.findall(
                    r"\b(\d{1,2})(?:\s*[-–]\s*(\d{1,2}))?\s*\+?\s*(?:years?|yrs?)\b",
                    " ".join(
                        str(v or "")
                        for v in (
                            doc.get("description"),
                            doc.get("ai_search_text"),
                            doc.get("title"),
                        )
                    ).casefold(),
                )
                numeric_experience = [
                    float(second or first) for first, second in exp_matches
                ]
                if numeric_experience:
                    if max(numeric_experience) >= float(plan.experience):
                        score += 10
                        matched.append("experience_match")
                    else:
                        score -= 10
                        matched.append("experience_below_request")
            if plan.entity == "company" and plan.industry and not plan.filters.get("is_supplier"):
                # "Hotel companies" means hotels, not businesses that sell to
                # them: prefer companies whose own industry is that domain.
                industries = [
                    normalize(str(v)) for v in all_values(doc, "company.industries.name")
                ]
                wanted_industry = _singular(
                    normalize(str(filter_rules.values_of(plan.industry)[0]))
                )
                if any(wanted_industry in v and "suppl" not in v for v in industries):
                    score += 60
                    matched.append("industry_match")
            if plan.category:
                matched.append("category_filter")
                score += 5
            if plan.date_from or plan.date_to:
                matched.append("date_filter")
                score += 3
            ranked.append((score, doc, matched))

        def recency(doc: dict) -> float:
            # Module date fields differ (jobs/articles: ISO strings in metadata).
            item = schema_map.schema(str(doc.get("entity_type") or ""))
            for path in item.created if item else ("created_at",):
                for value in all_values(doc, path):
                    parsed = parse_date(value)
                    if parsed:
                        stamp = parsed.timestamp()
                        if doc.get("entity_type") == "event" and stamp > now:
                            # Upcoming events first, soonest at the top; then
                            # past events, latest first.
                            return 2 * now - stamp
                        return stamp
            return 0.0

        now = time.time()

        def complete(matched: list[str]) -> int:
            return 1 if len(terms) < 2 or "all_terms" in matched else 0

        def proximity(doc: dict) -> int:
            if near["city"] and self._document_matches_filters(
                doc, entity=plan.entity, city=near["city"], country=None, status=None, is_live=None
            ):
                return 2
            if near["country"] and self._document_matches_filters(
                doc, entity=plan.entity, city=None, country=near["country"], status=None, is_live=None
            ):
                return 1
            return 0

        def order(item: tuple[float, dict, list[str]]) -> tuple:
            score, doc, matched = item
            tie = (-recency(doc), str(doc.get("_id")))
            if sort == "newest":
                return (-complete(matched), *tie)
            if sort == "salary_high":
                pay = pay_range(doc)
                return (-complete(matched), -(pay[1] if pay else -1.0), -score, *tie)
            if near:
                # Relevance first; the visitor's place only orders records
                # that answer the request equally well.
                place = proximity(doc)
                if place:
                    matched.append("near_you" if place == 2 else "in_your_country")
                level = {"exact": 2, "high": 1, None: 2}.get(relevance(matched), 0)
                return (-level, -place, -score, *tie)
            # Records containing every term, then score; equal relevance:
            # newer records first, then a stable id order.
            return (-complete(matched), -score, *tie)

        ranked.sort(key=order)
        return ranked
