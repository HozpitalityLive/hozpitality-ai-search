from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

from pymongo.collection import Collection

from .config import settings
from .normalization import normalize, tokens
from .observability import timed
from . import filters as filter_rules, schema_map
from .evidence import EVIDENCE_KEYS, hides_employer, matches_evidence


def _singular(token: str) -> str:
    token = token.casefold()
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _token_pattern(token: str) -> str:
    """Regex for a query token that also matches its singular form.

    The $text index stems words, but the regex fallback does not: without this
    "chefs" would never match a document titled "Executive Chef".
    """
    singular = _singular(token)
    if singular == token:
        return re.escape(token)
    return f"(?:{re.escape(token)}|{re.escape(singular)})"


# Filters without a structured field in the migrated documents: handled as
# evidence (accommodation, experience) or ranking signals by the service.
SOFT_FILTER_KEYS = {"salary_min", "salary_currency", "experience", "accommodation"}
# Schema facts that define WHAT a record is (supplier companies, supplier
# industries, supplier categories): a record without them never matches.
HARD_CONCEPT_KEYS = {"is_supplier", "industry_context", "supplier_category"}
# A record without the value never matches these.
REQUIRED_VALUE_KEYS = {"skill", "company", "company_size", "product_type", "condition"}
NAMED_EMPLOYER = (
    {"metadata.is_confidential": {"$ne": True}},
    {"metadata.hide_company_details": {"$ne": True}},
)
OWN_JOB_TEXT = ("title", "summary", "job.description", "job.tags")
# Date fields per module (jobs/articles store ISO strings in metadata).
DATE_PATHS = ("created_at", "dates.created_at", "metadata.created_at", "start_datetime", "award_date")


def _parse_date(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and len(value) >= 10:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def _object_id(value: str) -> Any:
    try:
        from bson import ObjectId

        if len(value) == 24 and ObjectId.is_valid(value):
            return ObjectId(value)
    except Exception:  # pragma: no cover - bson ships with pymongo
        return None
    return None

class SearchDocumentsRepository:
    """
    MongoDB retrieval layer over the existing search_documents collection.

    Phase 1:
    - MongoDB only
    - Uses the existing ai_search_text MongoDB text index
    - Does not create/drop production indexes
    - Supports exact phrase matching
    - Supports aliases and keywords
    - Supports entity filtering
    - Supports city/country filtering
    - Supports status/live filtering
    - Supports fallback token matching
    """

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

    def __init__(self, collection: Collection):
        self.collection = collection

    def ensure_indexes(self) -> None:
        """
        Keep the existing MongoDB indexes intact.

        The production collection already has a MongoDB text index on
        ai_search_text. MongoDB permits only one text index per collection,
        so Phase 1 uses the existing index rather than creating another one.
        """
        required = {
            "_id_",
            "idx_ai_search_text",
        }

        try:
            names = {
                index["name"]
                for index in self.collection.list_indexes()
            }

            missing = required - names

            if missing:
                raise RuntimeError(
                    "Missing required MongoDB search index(es): "
                    + ", ".join(sorted(missing))
                )

        except RuntimeError:
            raise

        except Exception:
            
            raise

    @staticmethod
    def _regex(value: str) -> dict[str, Any]:
        """
        Build a case-insensitive escaped regex.
        """
        return {
            "$regex": re.escape(normalize(value)),
            "$options": "i",
        }

    @staticmethod
    def _country_terms(value: str) -> list[str]:
        """
        Convert common country aliases into searchable variants.
        """
        normalized = normalize(value)

        aliases = {
            "uae": [
                "United Arab Emirates",
                "AE",
                "UAE",
            ],
            "u.a.e": [
                "United Arab Emirates",
                "AE",
                "UAE",
            ],
            "usa": [
                "United States",
                "US",
                "USA",
            ],
            "us": [
                "United States",
                "US",
                "USA",
            ],
            "uk": [
                "United Kingdom",
                "GB",
                "UK",
            ],
            "ua": [
                "Ukraine",
                "UA",
            ],
        }

        return aliases.get(normalized, [value])

    @staticmethod
    def _location_fields(entity: str | None, kind: str) -> list[str]:
        """Authoritative location paths per entity (schema_map.py).

        Each module stores its own location: a job's location never comes
        from its company, an award's city is the `location` string and its
        country is top-level, articles only carry countries.
        """
        return list(schema_map.location_paths(entity, kind))

    @staticmethod
    def _nested_values(doc: dict[str, Any], path: str) -> list[Any]:
        current: list[Any] = [doc]
        for part in path.split("."):
            nxt: list[Any] = []
            for item in current:
                if isinstance(item, dict):
                    value = item.get(part)
                    if isinstance(value, list):
                        nxt.extend(value)
                    elif value is not None:
                        nxt.append(value)
            current = nxt
        return current

    @staticmethod
    def _filter(
        entity: str | None,
        city: str | None,
        country: str | None,
        status: str | None,
        is_live: bool | None,
        structured: dict[str, Any] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Build MongoDB filters.

        Filters are intentionally based on the actual MongoDB schema used
        by search_documents.
        """
        clauses: list[dict[str, Any]] = []

        if entity:
            clauses.append({
                "entity_type": entity,
            })

        if is_live is not None:
            # Awards store liveness as is_active; FAQs only as status=active.
            live_clauses: list[dict[str, Any]] = [
                {"is_live": is_live},
                {"metadata.is_live": is_live},
                {"$and": [{"entity_type": "award"}, {"is_active": is_live}]},
            ]
            if is_live:
                live_clauses.append({"$and": [{"entity_type": "faq"}, {"status": "active"}]})
            clauses.append({"$or": live_clauses})

            if is_live is True:
                clauses.append({
                    "$or": [
                        {
                            "expires_at": {
                                "$exists": False,
                            }
                        },
                        {
                            "expires_at": None,
                        },
                        {
                            "expires_at": {
                                "$gte": datetime.now(timezone.utc),
                            }
                        },
                    ]
                })

        if status:
            pattern = re.escape(
                normalize(status)
            )

            clauses.append({
                "$or": [
                    {
                        "status": {
                            "$regex": f"^{pattern}$",
                            "$options": "i",
                        }
                    },
                    {
                        "metadata.status": {
                            "$regex": f"^{pattern}$",
                            "$options": "i",
                        }
                    },
                    {
                        "metadata.job_status": {
                            "$regex": f"^{pattern}$",
                            "$options": "i",
                        }
                    },
                ]
            })

        if city:
            pattern = re.escape(normalize(city))
            clauses.append({
                "$or": [
                    {path: {"$regex": pattern, "$options": "i"}}
                    for path in SearchDocumentsRepository._location_fields(entity, "city")
                ]
            })

        if country:
            country_clauses: list[dict[str, Any]] = []
            for term in SearchDocumentsRepository._country_terms(country):
                pattern = re.escape(normalize(term))
                country_clauses.extend(
                    {path: {"$regex": pattern, "$options": "i"}}
                    for path in SearchDocumentsRepository._location_fields(entity, "country")
                )
            clauses.append({"$or": country_clauses})

        structured = structured or {}

        # Structured filters use the exact paths written by the migration
        # scripts. Boolean schema facts (company.is_supplier) are equality
        # checks; names are case-insensitive substring matches.
        evidence_clause = SearchDocumentsRepository._evidence_prefilter(structured)
        if evidence_clause:
            clauses.append(evidence_clause)
        for key, value in structured.items():
            if value is None or key in SOFT_FILTER_KEYS or key in EVIDENCE_KEYS:
                continue
            clause = SearchDocumentsRepository._structured_clause(entity, key, value)
            if clause:
                clauses.append(clause)

        if date_from or date_to:
            date_clauses = []
            for path in DATE_PATHS:
                condition: dict[str, Any] = {}
                text_condition: dict[str, Any] = {}
                if date_from:
                    condition["$gte"] = date_from
                    text_condition["$gte"] = date_from.date().isoformat()
                if date_to:
                    condition["$lt"] = date_to
                    text_condition["$lt"] = date_to.date().isoformat()
                date_clauses.append({path: condition})
                date_clauses.append({path: text_condition})
            clauses.append({"$or": date_clauses})

        if not clauses:
            return {}

        return {
            "$and": clauses,
        }

    @staticmethod
    def _structured_clause(entity: str | None, key: str, value: Any) -> dict[str, Any] | None:
        if key in schema_map.DATE_FILTERS:
            paths = schema_map.DATE_FILTERS[key].get(entity or "", ())
            limit = SearchDocumentsRepository._date_limit(key, value)
            if not paths or limit is None:
                return None
            compare = "$lt" if key == "date_to" else "$gte"
            # Dates are stored as datetimes or ISO text, depending on the module.
            return {"$or": [
                condition
                for path in paths
                for condition in (
                    {path: {compare: limit}}, {path: {compare: limit.date().isoformat()}},
                )
            ]}
        if key == "mentions":
            return SearchDocumentsRepository._mentions_clause(entity, value)
        paths = schema_map.filter_paths(entity, key)
        if not paths:
            return None
        if isinstance(value, bool):
            return {"$or": [{path: value} for path in paths]}
        # "full time" and "Full-Time" are the same value.
        wanted = [
            re.sub(r"(?:\\ |\\-| |-)+", r"[\\s-]+", re.escape(normalize(str(v))))
            for v in filter_rules.values_of(value)
        ]
        pattern = wanted[0] if len(wanted) == 1 else f"(?:{'|'.join(wanted)})"
        if key == "industry_context":
            pattern = f"^{pattern}$"
        clause = {"$or": [{path: {"$regex": pattern, "$options": "i"}} for path in paths]}
        if entity == "job" and key == "company":
            # Filtering by employer must not reveal who is behind an
            # anonymous listing.
            return {"$and": [clause, *NAMED_EMPLOYER]}
        return clause

    @staticmethod
    def _date_limit(key: str, value: Any) -> datetime | None:
        """First moment that counts (posted_days, date_from) or no longer does."""
        midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        if key == "posted_days":
            return midnight - timedelta(days=int(value))
        parsed = _parse_date(str(value))
        if parsed is None:
            return None
        return parsed + timedelta(days=1) if key == "date_to" else parsed

    @staticmethod
    def _mentions_clause(entity: str | None, value: Any) -> dict[str, Any] | None:
        clauses = []
        for pattern in filter_rules.mention_patterns(value):
            wanted = {"$regex": rf"\b{pattern}", "$options": "i"}
            if entity == "job":
                # The search text of a job names its employer.
                clauses.append({"$or": [
                    *({path: wanted} for path in OWN_JOB_TEXT),
                    {"$and": [{"ai_search_text": wanted}, *NAMED_EMPLOYER]},
                ]})
            else:
                clauses.append({"ai_search_text": wanted})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    @staticmethod
    def _own_text(doc: dict[str, Any]) -> str:
        if doc.get("entity_type") == "job" and hides_employer(doc):
            values = [v for p in OWN_JOB_TEXT for v in SearchDocumentsRepository._nested_values(doc, p)]
            return " ".join(str(v) for v in values)
        return " ".join(str(doc.get(key) or "") for key in ("title", "ai_search_text"))

    @staticmethod
    def _evidence_prefilter(structured: dict[str, Any]) -> dict[str, Any] | None:
        """Cheap necessary condition for evidence filters.

        The exact check (evidence.matches_evidence) runs on every candidate;
        this only keeps records without any usable value out of the window.
        """
        clauses: list[dict[str, Any]] = []
        if structured.get("career_min") is not None or structured.get("career_max") is not None:
            years = float(structured.get("career_min") or 0)
            latest = datetime.now(timezone.utc) - timedelta(days=int(years * 365))
            clauses.append({"$or": [
                {"experience.start_date": {"$lte": latest}},
                {"experience.start_date": {"$gt": "", "$lte": latest.date().isoformat()}},
            ]})
        if structured.get("required_min") is not None or structured.get("required_max") is not None:
            pattern = {"$regex": r"\d\s*\+?\s*(?:years?|yrs?)", "$options": "i"}
            clauses.append({"$or": [{"summary": pattern}, {"job.description": pattern}, {"description": pattern}]})
        if structured.get("pay_min") is not None or structured.get("pay_max") is not None:
            pattern = {"$regex": r"\d,?\d{2}"}
            clauses.append({"$or": [{"job.salary.description": pattern}, {"job.salary.range.name": pattern}]})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    @staticmethod
    def _projection() -> dict[str, Any]:
        """Exclude only heavy/irrelevant fields.

        The migrated documents carry many module-specific top-level fields
        (summary, sub_title, content, seller, categories, pricing, dates,
        flags, country, year, website, ...). An inclusion list silently
        dropped several of them, so exclude what search never needs instead.

        IMPORTANT: textScore ($meta) is added only to $text queries.
        """
        return {
            "embedding": 0,
            "migration": 0,
            "filter_questions": 0,
            "testimonials": 0,
            "education": 0,
            "certifications": 0,
            "package": 0,
            "posted_by": 0,
            "walk_in": 0,
            "coordinates": 0,
            "engagement": 0,
        }

    def _exact_candidates(
        self,
        query: str,
        filters: dict[str, Any],
        limit: int,
    ) -> list[dict[str, Any]]:
        """
        Retrieve high-confidence exact title/alias/keyword matches.

        This query intentionally uses regex only.

        Therefore textScore MUST NOT be requested here.
        """

        phrase = re.escape(
            normalize(query)
        )

        if not phrase:
            return []

        field_clauses = [
            {
                "title": {
                    "$regex": f"^{phrase}$",
                    "$options": "i",
                }
            },
            {
                "search_aliases": {
                    "$regex": f"^{phrase}$",
                    "$options": "i",
                }
            },
            {
                "search_keywords": {
                    "$regex": f"^{phrase}$",
                    "$options": "i",
                }
            },
            {
                "question": {
                    "$regex": f"^{phrase}\\??$",
                    "$options": "i",
                }
            },
        ]

        query_filter: dict[str, Any]

        if filters:
            query_filter = {
                "$and": [
                    filters,
                    {
                        "$or": field_clauses,
                    },
                ]
            }
        else:
            query_filter = {
                "$or": field_clauses,
            }

        with timed("mongo_ms"):
            return list(
                self.collection.find(
                    query_filter,
                    self._projection(),
                )
                .limit(limit)
                .max_time_ms(settings.mongodb_max_time_ms)
            )

    def vocabulary(
        self,
        limit: int = 60000,
    ) -> list[str]:
        """
        Build a bounded vocabulary from compact searchable fields.

        This deliberately avoids scanning the large ai_search_text field.
        """

        values: set[str] = set()

        projection = {
            "_id": 0,
            "title": 1,
            "search_aliases": 1,
            "search_keywords": 1,
        }

        cursor = self.collection.find(
            {},
            projection,
            batch_size=5000,
        )

        for doc in cursor:
            raw_values: list[Any] = [
                doc.get("title")
            ]

            raw_values.extend(
                doc.get("search_aliases") or []
            )

            raw_values.extend(
                doc.get("search_keywords") or []
            )

            for value in raw_values:
                if not isinstance(value, str):
                    continue

                for token in re.findall(
                    r"[a-z0-9][a-z0-9&'-]*",
                    value.casefold(),
                ):
                    if len(token) < 3:
                        continue

                    values.add(token)

                    if len(values) >= limit:
                        return sorted(values)

        return sorted(values)

    def suggest_vocabulary(
        self,
        token: str,
        limit: int = 200,
    ) -> list[str]:
        """
        Return likely vocabulary terms for one misspelled token.

        Candidates are retrieved only from compact title/alias/keyword
        fields, avoiding a full ai_search_text scan.
        """

        normalized = normalize(token)

        if len(normalized) < 3:
            return []

        prefix = re.escape(
            normalized[:2]
        )

        suffix = re.escape(
            normalized[-1]
        )

        pattern = (
            f"^{prefix}.*{suffix}$"
        )

        projection = {
            "_id": 0,
            "title": 1,
            "search_aliases": 1,
            "search_keywords": 1,
        }

        query = {
            "$or": [
                {
                    "title": {
                        "$regex": pattern,
                        "$options": "i",
                    }
                },
                {
                    "search_aliases": {
                        "$regex": pattern,
                        "$options": "i",
                    }
                },
                {
                    "search_keywords": {
                        "$regex": pattern,
                        "$options": "i",
                    }
                },
            ]
        }

        terms: set[str] = set()

        try:
            cursor = self.collection.find(
                query,
                projection,
            ).limit(limit)

            for doc in cursor:
                values = [
                    doc.get("title"),
                    *(doc.get("search_aliases") or []),
                    *(doc.get("search_keywords") or []),
                ]

                for value in values:
                    if not isinstance(value, str):
                        continue

                    for candidate in re.findall(
                        r"[a-z0-9][a-z0-9&'-]*",
                        value.casefold(),
                    ):
                        if len(candidate) >= 3:
                            terms.add(candidate)

        except Exception:
            return []

        return sorted(terms)

    @staticmethod
    def _document_matches_filters(
        doc: dict[str, Any],
        *,
        entity: str | None,
        city: str | None,
        country: str | None,
        status: str | None,
        is_live: bool | None,
        structured: dict[str, Any] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> bool:
        """Defensive hard-filter check after MongoDB candidate retrieval."""
        if entity and str(doc.get("entity_type") or "").casefold() != entity.casefold():
            return False

        metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}

        if is_live is not None:
            live_values = [doc.get("is_live"), metadata.get("is_live")]
            if doc.get("entity_type") == "award":
                live_values.append(doc.get("is_active"))
            if doc.get("entity_type") == "faq" and "is_live" not in doc:
                live_values.append(doc.get("status") == "active")
            if not any(value is is_live for value in live_values):
                return False
            if is_live is True:
                expiry = doc.get("expires_at")
                if isinstance(expiry, datetime) and expiry < datetime.now(timezone.utc):
                    return False

        if status:
            wanted = normalize(status)
            statuses = [doc.get("status"), metadata.get("status"), metadata.get("job_status")]
            if not any(isinstance(value, str) and normalize(value) == wanted for value in statuses):
                return False

        doc_entity = entity or str(doc.get("entity_type") or "") or None

        if city:
            wanted = normalize(city)
            values: list[Any] = []
            for path in SearchDocumentsRepository._location_fields(doc_entity, "city"):
                values.extend(SearchDocumentsRepository._nested_values(doc, path))
            if not any(isinstance(value, str) and wanted in normalize(value) for value in values):
                return False

        if country:
            wanted_terms = [normalize(term) for term in SearchDocumentsRepository._country_terms(country)]
            values = []
            for path in SearchDocumentsRepository._location_fields(doc_entity, "country"):
                values.extend(SearchDocumentsRepository._nested_values(doc, path))
            normalized_values = [normalize(value) for value in values if isinstance(value, str)]
            # Short codes ("in", "ae") must match exactly; substring matching
            # would let "IN" (India) satisfy "Argentina".
            if not any(
                term == value or (len(value) > 3 and len(term) > 3 and (term in value or value in term))
                for term in wanted_terms
                for value in normalized_values
            ):
                return False

        structured = structured or {}
        if EVIDENCE_KEYS & set(structured) and not matches_evidence(doc, structured):
            return False

        def loose(value: Any) -> str:
            return " ".join(normalize(str(value)).replace("-", " ").split())

        def nested_values(obj: Any, path: str) -> list[Any]:
            current = [obj]
            for part in path.split("."):
                nxt = []
                for item in current:
                    if isinstance(item, dict):
                        value = item.get(part)
                        if isinstance(value, list):
                            nxt.extend(value)
                        else:
                            nxt.append(value)
                current = nxt
            return [v for v in current if v is not None]

        for key, wanted in structured.items():
            if wanted is None or key in SOFT_FILTER_KEYS or key in EVIDENCE_KEYS:
                continue
            if key in schema_map.DATE_FILTERS:
                limit = SearchDocumentsRepository._date_limit(key, wanted)
                stored = [
                    _parse_date(value)
                    for path in schema_map.DATE_FILTERS[key].get(doc_entity or "", ())
                    for value in nested_values(doc, path)
                ]
                stored = [value for value in stored if value]
                if limit and schema_map.filter_applies(doc_entity, key) and not any(
                    value < limit if key == "date_to" else value >= limit for value in stored
                ):
                    return False
                continue
            if key == "mentions":
                text = SearchDocumentsRepository._own_text(doc)
                if not all(re.search(rf"\b{p}", text, re.I) for p in filter_rules.mention_patterns(wanted)):
                    return False
                continue
            if key == "company" and hides_employer(doc):
                return False
            paths = schema_map.filter_paths(doc_entity, key)
            if not paths:
                continue
            present = []
            for path in paths:
                present.extend(nested_values(doc, path))
            if not present:
                if key in HARD_CONCEPT_KEYS or key in REQUIRED_VALUE_KEYS:
                    return False
                continue
            if isinstance(wanted, bool):
                if wanted not in [bool(v) for v in present]:
                    return False
            elif key == "industry_context":
                if normalize(str(wanted)) not in {normalize(str(v)) for v in present}:
                    return False
            elif not any(loose(w) in loose(v) for w in filter_rules.values_of(wanted) for v in present):
                return False

        def numeric_values(paths: tuple[str, ...]) -> list[float]:
            out = []
            for path in paths:
                for value in nested_values(doc, path):
                    if isinstance(value, (int, float)):
                        out.append(float(value))
                    elif isinstance(value, str):
                        m = re.search(r"\d+(?:\.\d+)?", value)
                        if m:
                            out.append(float(m.group(0)))
            return out

        if date_from or date_to:
            date_values = []
            for path in DATE_PATHS:
                date_values.extend(nested_values(doc, path))
            date_values = [d for d in (_parse_date(v) for v in date_values) if d]
            if date_values:
                chosen = max(date_values)
                if date_from and chosen < date_from:
                    return False
                if date_to and chosen >= date_to:
                    return False

        return True

    _TAXONOMY_TTL_SECONDS = 300

    def _taxonomy_nodes(self) -> list[dict[str, Any]]:
        """search_taxonomy nodes (cached per repository for a few minutes)."""
        import time

        cached = getattr(self, "_taxonomy_cache", None)
        if cached and time.monotonic() - cached[0] < self._TAXONOMY_TTL_SECONDS:
            return cached[1]
        try:
            nodes = list(
                self.collection.database[settings.taxonomy_collection]
                .find({"source": {"$ne": "platform"}}, {"_id": 0, "slug": 1, "name": 1, "synonyms": 1, "parent": 1})
                .limit(5000)
            )
        except Exception:
            nodes = []
        self._taxonomy_cache = (time.monotonic(), nodes)
        return nodes

    def concept_slugs(self, query: str) -> list[str]:
        """Taxonomy concepts the query names, with all their descendants."""
        text = " ".join(str(query or "").casefold().split())
        if not text:
            return []
        nodes = self._taxonomy_nodes()
        named = []
        for node in nodes:
            names = [node.get("name") or "", *(node.get("synonyms") or [])]
            for name in names:
                name = " ".join(str(name).casefold().split())
                if name and re.search(rf"(?<![\w&]){re.escape(name)}(?![\w&])", text):
                    named.append(node["slug"])
                    break
        children: dict[str, list[str]] = {}
        for node in nodes:
            if node.get("parent"):
                children.setdefault(node["parent"], []).append(node["slug"])
        out: list[str] = []
        stack = list(named)
        while stack:
            slug = stack.pop()
            if slug in out:
                continue
            out.append(slug)
            stack.extend(children.get(slug, []))
        return out

    def _concept_candidates(self, query: str, filters: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        slugs = self.concept_slugs(query)
        if not slugs or limit <= 0:
            return []
        concept_filter: dict[str, Any] = {"enrichment.concepts.slug": {"$in": slugs}}
        if filters:
            concept_filter = {"$and": [filters, concept_filter]}
        try:
            with timed("mongo_ms"):
                return list(
                    self.collection.find(concept_filter, self._projection())
                    .limit(limit)
                    .max_time_ms(settings.mongodb_max_time_ms)
                )
        except Exception:
            return []

    def fetch_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Fetch documents by _id, preserving the requested order.

        Accepts string ids; 24-hex ids are also matched as ObjectId because
        production _id values may be either.
        """
        ids = [str(value) for value in ids if str(value).strip()]
        if not ids:
            return []
        lookup: list[Any] = list(ids)
        for value in ids:
            oid = _object_id(value)
            if oid is not None:
                lookup.append(oid)
        with timed("mongo_ms"):
            docs = list(
                self.collection.find(
                    {"_id": {"$in": lookup}},
                    self._projection(),
                ).max_time_ms(settings.mongodb_max_time_ms)
            )
        by_id = {str(doc.get("_id")): doc for doc in docs}
        return [by_id[value] for value in ids if value in by_id]

    def browse(
        self,
        *,
        entity: str | None,
        city: str | None,
        country: str | None,
        status: str | None,
        is_live: bool | None,
        limit: int = 100,
        structured: dict[str, Any] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Filter-only retrieval ("events in Dubai"), newest first.

        Requires an entity or a location so it can never become an unbounded
        collection scan of every document type.
        """
        if not (entity or city or country):
            return []
        filters = self._filter(
            entity=entity,
            city=city,
            country=country,
            status=status,
            is_live=is_live,
            structured=structured,
            date_from=date_from,
            date_to=date_to,
        )
        try:
            with timed("mongo_ms"):
                docs = list(
                    self.collection.find(filters, self._projection())
                    .sort([(path, -1) for path in (schema_map.schema(entity).created if schema_map.schema(entity) else ("created_at",))] + [("_id", 1)])
                    .limit(min(max(int(limit), 1), settings.search_window_max))
                    .max_time_ms(settings.mongodb_max_time_ms)
                )
        except Exception:
            return []
        return [
            doc
            for doc in docs
            if self._document_matches_filters(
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
        ]

    def facet_values(
        self,
        *,
        entity: str,
        path: str,
        extra: dict[str, Any] | None = None,
        city: str | None = None,
        country: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Distinct values (with record counts) of a concept stored inside
        documents, e.g. company.supplier_categories.name. Database-backed:
        only values that exist on real records are returned."""
        extra = extra or {}
        unwind = path.rsplit(".", 1)[0]
        base = self._filter(entity=entity, city=city, country=country, status=None, is_live=None)
        doc_match = [base] if base else []
        doc_match += [{key: value} for key, value in extra.items()]
        element_match = {key: value for key, value in extra.items() if key.startswith(unwind + ".")}
        pipeline: list[dict[str, Any]] = [
            {"$match": {"$and": doc_match} if doc_match else {}},
            {"$project": {"_id": 1, unwind: 1}},
            {"$unwind": f"${unwind}"},
        ]
        if element_match:
            pipeline.append({"$match": element_match})
        pipeline += [
            {"$group": {"_id": f"${path}", "count": {"$sum": 1}}},
            {"$match": {"_id": {"$nin": [None, ""]}}},
            {"$sort": {"count": -1, "_id": 1}},
            {"$limit": limit},
        ]
        try:
            with timed("mongo_ms"):
                rows = list(self.collection.aggregate(pipeline, maxTimeMS=settings.mongodb_max_time_ms))
        except TypeError:  # test doubles without maxTimeMS support
            with timed("mongo_ms"):
                rows = list(self.collection.aggregate(pipeline))
        return [{"name": str(r["_id"]), "count": int(r["count"])} for r in rows if isinstance(r.get("_id"), str)]

    def find_by_titles(self, entity: str, titles: list[str], limit: int = 5) -> list[dict[str, Any]]:
        """Exact (case-insensitive) title lookup, e.g. company profiles by name."""
        clauses = [
            {"title": {"$regex": f"^{re.escape(title.strip())}$", "$options": "i"}}
            for title in titles
            if isinstance(title, str) and title.strip()
        ]
        if not clauses:
            return []
        with timed("mongo_ms"):
            return list(
                self.collection.find(
                    {"$and": [{"entity_type": entity}, {"$or": clauses}]},
                    self._projection(),
                )
                .limit(limit)
                .max_time_ms(settings.mongodb_max_time_ms)
            )

    def find_by_name(self, entity: str, name: str, limit: int = 12) -> list[dict[str, Any]]:
        """Records whose title contains the name as whole words."""
        words = [w for w in re.split(r"\s+", name.strip()) if w][:8]
        if not words or len(name.strip()) < 2:
            return []
        pattern = r"(?:^|[^A-Za-z0-9])" + r"\s+".join(re.escape(w) for w in words) + r"(?:$|[^A-Za-z0-9])"
        with timed("mongo_ms"):
            exact = self.find_by_titles(entity, [name], limit=limit)
            if exact:
                return exact
            return list(
                self.collection.find(
                    {"entity_type": entity, "title": {"$regex": pattern, "$options": "i"}},
                    self._projection(),
                )
                .limit(limit)
                .max_time_ms(settings.mongodb_max_time_ms)
            )

    def certifications(self, ids: list[str]) -> dict[str, list[str]]:
        """Names of the certificates on profiles (never the files)."""
        with timed("mongo_ms"):
            rows = list(
                self.collection.find(
                    {"_id": {"$in": list(ids)}, "entity_type": "professional"},
                    {"certifications.name": 1},
                ).max_time_ms(settings.mongodb_max_time_ms)
            )
        return {
            str(row["_id"]): [
                str(c["name"]) for c in row.get("certifications") or []
                if isinstance(c, dict) and c.get("name")
            ]
            for row in rows
        }

    def count_search_matches(
        self,
        query: str,
        *,
        entity: str | None,
        city: str | None,
        country: str | None,
        status: str | None,
        is_live: bool | None,
        structured: dict[str, Any] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> int:
        """Count records matching the lexical search query and hard filters.

        This count is intentionally independent of the UI result limit. The
        search endpoint returns only the top page, while the assistant needs
        the total number of matching records for statements such as:
        "I found 240 waiter jobs. Here are the top 5."

        The count uses MongoDB's existing text index so it does not require
        loading every matching document into Python. If the text index path
        fails, fall back to the same token-regex semantics used by search().
        """
        query = str(query or '').strip()
        if not query or not tokens(query):
            return 0

        filters = self._filter(
            entity=entity,
            city=city,
            country=country,
            status=status,
            is_live=is_live,
            structured=structured,
            date_from=date_from,
            date_to=date_to,
        )

        text_filter: dict[str, Any] = {
            "$text": {"$search": query}
        }
        if filters:
            text_filter = {"$and": [text_filter, filters]}

        try:
            with timed("mongo_ms"):
                return int(
                    self.collection.count_documents(
                        text_filter,
                        maxTimeMS=settings.mongodb_max_time_ms,
                    )
                )
        except Exception:
            pass

        # Fallback for environments where the text index is unavailable or
        # MongoDB rejects the particular text expression. This mirrors the
        # token fallback used by search(), but counts instead of limiting to
        # the first 100 documents.
        q_tokens = [t for t in tokens(query) if len(t) >= 3]
        if not q_tokens:
            return 0

        token_clauses: list[dict[str, Any]] = []
        for token in q_tokens[:8]:
            pattern = _token_pattern(token)
            token_clauses.append({
                "$or": [
                    {field: {"$regex": pattern, "$options": "i"}}
                    for field in schema_map.search_fields(entity)
                ]
            })

        fallback_filter: dict[str, Any] = {"$and": token_clauses}
        if filters:
            fallback_filter = {"$and": [filters, fallback_filter]}

        try:
            with timed("mongo_ms"):
                return int(
                    self.collection.count_documents(
                        fallback_filter,
                        maxTimeMS=settings.mongodb_max_time_ms,
                    )
                )
        except Exception:
            return 0

    @staticmethod
    def all_terms_text(query: str) -> str | None:
        """$text expression that requires every term (quoted terms are ANDed)."""
        terms = list(dict.fromkeys(_singular(t) for t in tokens(query)))[:8]
        terms = [t.replace('"', "") for t in terms]
        return " ".join(f'"{t}"' for t in terms if t) or None

    def count_records(
        self,
        query: str,
        *,
        entity: str | None,
        city: str | None = None,
        country: str | None = None,
        status: str | None = None,
        is_live: bool | None = None,
        structured: dict[str, Any] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        predicate: Any = None,
    ) -> tuple[int, bool]:
        """(records containing every search term, whether that count is exact).

        Without a query it counts the filters alone. A filter that has to be
        read from text or dated entries is checked record by record over a
        small projection; above EVIDENCE_SCAN_LIMIT the count is a minimum.
        """
        structured = structured or {}
        filters = self._filter(
            entity=entity, city=city, country=country, status=status, is_live=is_live,
            structured=structured, date_from=date_from, date_to=date_to,
        )
        query = str(query or "").strip()
        matches: list[dict[str, Any]] = []
        if query and tokens(query):
            text = self.all_terms_text(query)
            if text:
                clause: dict[str, Any] = {"$text": {"$search": text}}
                matches.append({"$and": [clause, filters]} if filters else clause)
            token_clauses = [
                {"$or": [
                    {field: {"$regex": _token_pattern(t), "$options": "i"}}
                    for field in (*schema_map.search_fields(entity), "ai_search_text")
                ]}
                for t in [t for t in tokens(query) if len(t) >= 2][:8]
            ]
            if token_clauses:
                matches.append({"$and": [*([filters] if filters else []), *token_clauses]})
        elif filters:
            matches.append(filters)

        evidence = {k: v for k, v in structured.items() if k in EVIDENCE_KEYS}
        for match in matches:
            try:
                with timed("mongo_ms"):
                    if not evidence and predicate is None:
                        return int(
                            self.collection.count_documents(
                                match, maxTimeMS=settings.mongodb_max_time_ms
                            )
                        ), True
                    cap = settings.evidence_scan_limit
                    seen = count = 0
                    for doc in (
                        self.collection.find(
                            match,
                            {
                                "entity_type": 1, "title": 1, "summary": 1, "description": 1,
                                "experience.start_date": 1, "experience.end_date": 1,
                                "experience.is_currently_working": 1,
                                "job.description": 1, "job.salary": 1, "job.levels": 1,
                                "job.roles": 1, "job.tags": 1,
                                "professional.job_level": 1, "professional.job_role": 1,
                                "professional.resume_title": 1,
                            },
                        )
                        .limit(cap)
                        .max_time_ms(settings.mongodb_max_time_ms)
                    ):
                        seen += 1
                        if evidence and not matches_evidence(doc, evidence):
                            continue
                        if predicate is not None and not predicate(doc):
                            continue
                        count += 1
                    return count, seen < cap
            except Exception:
                continue
        return 0, False

    def common_values(self, entity: str, path: str, limit: int = 8) -> list[str]:
        """Most used stored values of a field, e.g. company industries."""
        extra = (
            {key: value for clause in NAMED_EMPLOYER for key, value in clause.items()}
            if entity == "job" and path.startswith("company.")
            else None
        )
        rows = self.facet_values(entity=entity, path=path, limit=limit + 1, extra=extra)
        return [r["name"] for r in rows if normalize(r["name"]) != "supplier"][:limit]

    def open_job_counts(self, company_ids: list[Any]) -> dict[str, int]:
        """Open jobs per company id. Confidential jobs are left out, so the
        number can never reveal who is behind an anonymous listing."""
        ids: list[Any] = []
        for value in company_ids:
            ids.append(value)
            try:
                ids.append(int(value))
            except (TypeError, ValueError):
                pass
        if not ids:
            return {}
        pipeline = [
            {"$match": {
                "entity_type": "job", "company.id": {"$in": ids},
                "metadata.is_confidential": {"$ne": True},
                "metadata.hide_company_details": {"$ne": True},
            }},
            {"$group": {"_id": "$company.id", "count": {"$sum": 1}}},
        ]
        try:
            with timed("mongo_ms"):
                rows = list(self.collection.aggregate(pipeline))
        except Exception:
            return {}
        return {str(r["_id"]): int(r["count"]) for r in rows}

    def newest_change(self, ids: list[str]) -> str | None:
        """Most recent stored update/creation date among records (ISO day)."""
        if not ids:
            return None
        newest: datetime | None = None
        try:
            with timed("mongo_ms"):
                rows = list(
                    self.collection.find(
                        {"_id": {"$in": list(ids)}},
                        {"updated_at": 1, "created_at": 1, "metadata.updated_at": 1,
                         "metadata.created_at": 1, "dates": 1},
                    )
                )
        except Exception:
            return None
        now = datetime.now(timezone.utc)
        for row in rows:
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            dates = row.get("dates") if isinstance(row.get("dates"), dict) else {}
            for value in (
                row.get("updated_at"), row.get("created_at"), meta.get("updated_at"),
                meta.get("created_at"), dates.get("updated_at"), dates.get("created_at"),
            ):
                parsed = _parse_date(value)
                if parsed and parsed <= now and (newest is None or parsed > newest):
                    newest = parsed
        return newest.date().isoformat() if newest else None

    def _match_filters(
        self,
        query: str,
        *,
        entity: str | None,
        city: str | None,
        country: str | None,
        structured: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Candidate match filters for a query: text index first, then the
        token-regex fallback (same semantics as count_search_matches)."""
        filters = self._filter(
            entity=entity, city=city, country=country, status=None, is_live=None,
            structured=structured,
        )
        query = str(query or "").strip()
        if not query or not tokens(query):
            return [filters] if filters else []
        text_filter: dict[str, Any] = {"$text": {"$search": query}}
        if filters:
            text_filter = {"$and": [text_filter, filters]}
        candidates = [text_filter]
        q_tokens = [t for t in tokens(query) if len(t) >= 3][:8]
        if q_tokens:
            token_clauses = [
                {"$or": [
                    {field: {"$regex": _token_pattern(token), "$options": "i"}}
                    for field in schema_map.search_fields(entity)
                ]}
                for token in q_tokens
            ]
            fallback: dict[str, Any] = {"$and": token_clauses}
            if filters:
                fallback = {"$and": [filters, fallback]}
            candidates.append(fallback)
        return candidates

    def top_values(
        self,
        query: str,
        *,
        entity: str,
        path: str,
        city: str | None = None,
        country: str | None = None,
        structured: dict[str, Any] | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Most common values of a field among records matching a query,
        e.g. the companies with the most open chef jobs in Dubai."""
        for match in self._match_filters(
            query, entity=entity, city=city, country=country, structured=structured
        ):
            if path.startswith("company."):
                # Confidential jobs must never reveal their employer.
                match = {"$and": [match, {"metadata.is_confidential": {"$ne": True}},
                                  {"metadata.hide_company_details": {"$ne": True}}]}
            pipeline: list[dict[str, Any]] = [
                {"$match": match},
                {"$group": {"_id": f"${path}", "count": {"$sum": 1}}},
                {"$match": {"_id": {"$nin": [None, ""]}}},
                {"$sort": {"count": -1, "_id": 1}},
                {"$limit": limit},
            ]
            try:
                with timed("mongo_ms"):
                    try:
                        rows = list(self.collection.aggregate(pipeline, maxTimeMS=settings.mongodb_max_time_ms))
                    except TypeError:  # test doubles without maxTimeMS support
                        rows = list(self.collection.aggregate(pipeline))
            except Exception:
                continue
            return [
                {"name": str(r["_id"]), "count": int(r["count"])}
                for r in rows
                if isinstance(r.get("_id"), str)
            ]
        return []

    def matching_docs(
        self,
        query: str,
        *,
        entity: str,
        city: str | None = None,
        country: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Raw matching records (for aggregating ids, e.g. job alerts)."""
        for match in self._match_filters(query, entity=entity, city=city, country=country):
            try:
                with timed("mongo_ms"):
                    return list(
                        self.collection.find(match, self._projection())
                        .limit(limit)
                        .max_time_ms(settings.mongodb_max_time_ms)
                    )
            except Exception:
                continue
        return []

    def package_faqs(self) -> list[dict[str, Any]]:
        """The package/pricing FAQ records (faq documents with package_details)."""
        try:
            with timed("mongo_ms"):
                return list(
                    self.collection.find(
                        {"entity_type": "faq", "package_details": {"$exists": True}},
                        {"answer": 1, "question": 1, "title": 1, "package_details": 1},
                    )
                    .limit(20)
                    .max_time_ms(settings.mongodb_max_time_ms)
                )
        except Exception:
            return []

    def company_jobs(self, company_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Open jobs posted by one company (by the company's user id)."""
        try:
            cid: Any = int(company_id)
        except (TypeError, ValueError):
            return []
        try:
            with timed("mongo_ms"):
                return list(
                    self.collection.find(
                        {"entity_type": "job", "company.id": cid},
                        {"title": 1, "job.title": 1, "location": 1, "metadata.created_at": 1, "slug": 1, "source": 1},
                    )
                    .limit(limit)
                    .max_time_ms(settings.mongodb_max_time_ms)
                )
        except Exception:
            return []

    def country_of_city(self, city: str | None) -> str | None:
        """Country of a city, read from records stored with that city.

        Used for the "nothing in this city, try the country" fallback, so
        cities outside the built-in list work too. Cached per process.
        """
        if not city:
            return None
        cache = self.__dict__.setdefault("_city_country_cache", {})
        key = city.casefold()
        if key in cache:
            return cache[key]
        from .evidence import location_parts

        country = None
        try:
            filters = self._filter(None, city, None, None, None)
            for doc in self.collection.find(filters, {"location": 1, "country": 1}).limit(20):
                name = location_parts(doc).get("country")
                if name and "," not in name:
                    country = name
                    break
        except Exception:
            country = None
        if len(cache) > 2000:
            cache.clear()
        cache[key] = country
        return country

    def search(
        self,
        query: str,
        *,
        entity: str | None,
        city: str | None,
        country: str | None,
        status: str | None,
        is_live: bool | None,
        limit: int,
        structured: dict[str, Any] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        sort: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search MongoDB search_documents.

        Retrieval order:
        1. Exact title/alias/keyword match
        2. Existing MongoDB ai_search_text text index
        3. Token fallback against title/aliases/keywords

        Ranking is handled separately by ranking.py.
        """

        filters = self._filter(
            entity=entity,
            city=city,
            country=country,
            status=status,
            is_live=is_live,
            structured=structured,
            date_from=date_from,
            date_to=date_to,
        )

        if not tokens(query):
            return []

        candidate_limit = min(
            max(int(limit or 0), settings.search_window), settings.search_window_max
        )
        created = schema_map.schema(entity).created if schema_map.schema(entity) else ()
        newest_first = [(path, -1) for path in created] if sort == "newest" else []

        docs: list[dict[str, Any]] = []

        docs.extend(
            self._exact_candidates(
                query,
                filters,
                candidate_limit,
            )
        )

        seen = {
            str(doc.get("_id"))
            for doc in docs
        }
        text_failed = False

        try:
            """
            IMPORTANT:

            textScore is added ONLY here because this query contains
            the MongoDB $text operator.

            The common projection intentionally does not contain
            $meta textScore.
            """

            text_projection = self._projection()

            text_projection["text_score"] = {
                "$meta": "textScore"
            }

            text_filter: dict[str, Any] = {
                "$text": {
                    "$search": query.strip(),
                }
            }

            if filters:
                text_filter = {
                    "$and": [
                        text_filter,
                        filters,
                    ]
                }

            # Records containing every term first. A broad OR query ("executive
            # chef") matches thousands of records on one word alone, which
            # could push complete matches out of the candidate window.
            text_docs: list[dict[str, Any]] = []
            all_terms = self.all_terms_text(query) if len(tokens(query)) > 1 else None
            if all_terms:
                strict_text: dict[str, Any] = {"$text": {"$search": all_terms}}
                with timed("mongo_ms"):
                    text_docs = list(
                        self.collection.find(
                            {"$and": [strict_text, filters]} if filters else strict_text,
                            text_projection,
                        )
                        .sort(newest_first or [("text_score", {"$meta": "textScore"}), ("_id", 1)])
                        .limit(candidate_limit)
                        .max_time_ms(settings.mongodb_max_time_ms)
                    )

            if len(text_docs) < candidate_limit:
                with timed("mongo_ms"):
                    text_docs.extend(
                        self.collection.find(
                            text_filter,
                            text_projection,
                        )
                        .sort(newest_first or [("text_score", {"$meta": "textScore"}), ("_id", 1)])
                        .limit(candidate_limit)
                        .max_time_ms(settings.mongodb_max_time_ms)
                    )

            for doc in text_docs:
                doc_id = str(
                    doc.get("_id")
                )

                if doc_id not in seen:
                    docs.append(doc)
                    seen.add(doc_id)

        except Exception:
            """
            Do not make the whole search unavailable because MongoDB
            rejects a particular text expression.

            Exact and fallback retrieval can still return results.
            """
            text_failed = True

        q_tokens = [
            token
            for token in tokens(query)
            if len(token) >= 3
        ]

        if q_tokens and len(docs) < candidate_limit:

            token_clauses: list[dict[str, Any]] = []

            for token in q_tokens[:8]:

                pattern = _token_pattern(token)

                # Fields per module from the migration: professionals have no
                # keywords/aliases (role, resume title, skills instead); FAQs
                # have question/answer instead of a title.
                token_clauses.append({
                    "$or": [
                        {field: {"$regex": pattern, "$options": "i"}}
                        for field in schema_map.search_fields(entity)
                    ]
                })

            fallback_filter: dict[str, Any] = {
                "$and": token_clauses,
            }

            if filters:
                fallback_filter = {
                    "$and": [
                        filters,
                        fallback_filter,
                    ]
                }

            try:
                with timed("mongo_ms"):
                    cursor = self.collection.find(
                        fallback_filter,
                        self._projection(),
                    )
                    if newest_first:
                        cursor = cursor.sort(newest_first)
                    fallback_docs = list(
                        cursor
                        .limit(candidate_limit)
                        .max_time_ms(settings.mongodb_max_time_ms)
                    )

                for doc in fallback_docs:
                    doc_id = str(
                        doc.get("_id")
                    )

                    if doc_id not in seen:
                        docs.append(doc)
                        seen.add(doc_id)

            except Exception:
                pass

            # When the $text index path failed, the AND fallback is too strict
            # for natural-language queries. Emulate $text's OR semantics; the
            # ranker orders candidates by token coverage. Only used on $text
            # failure so healthy production traffic never pays for this scan.
            if text_failed and len(docs) < 5:
                # $text indexes ai_search_text, so the emulation must too.
                any_filter: dict[str, Any] = {"$or": [
                    {field: {"$regex": _token_pattern(token), "$options": "i"}}
                    for token in q_tokens[:8]
                    for field in (*schema_map.search_fields(entity), "ai_search_text")
                ]}
                if filters:
                    any_filter = {"$and": [filters, any_filter]}
                try:
                    with timed("mongo_ms"):
                        any_docs = list(
                            self.collection.find(any_filter, self._projection())
                            .limit(candidate_limit)
                            .max_time_ms(settings.mongodb_max_time_ms)
                        )
                    for doc in any_docs:
                        doc_id = str(doc.get("_id"))
                        if doc_id not in seen:
                            docs.append(doc)
                            seen.add(doc_id)
                except Exception:
                    pass

        # Centralized search intelligence: documents the sync tagged with a
        # hospitality category the query names, including its subcategories
        # ("hotel linen" -> suppliers/products of bedsheets, duvets, ...).
        if len(docs) < candidate_limit:
            for doc in self._concept_candidates(query, filters, candidate_limit - len(docs)):
                doc_id = str(doc.get("_id"))
                if doc_id not in seen:
                    docs.append(doc)
                    seen.add(doc_id)

        # Defensive hard-filter after retrieval.
        docs = [
            doc
            for doc in docs
            if self._document_matches_filters(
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
        ]

        return docs[:candidate_limit]
