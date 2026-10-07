"""Regression tests for hospitality-domain entity resolution.

Hozpitality has no hotel/accommodation entity. Hospitality domains describe
company records unless an explicit job/professional entity noun is present.
"""

from ai_search.app.intent import classify
from ai_search.app.query_understanding import clarification_for, understand
from ai_search.app.dialogue import interpret


def test_domain_only_hotel_query_maps_to_company():
    plan = understand("best hotels in Los Angeles")
    assert plan.entity == "company"
    assert plan.industry == "hotel"
    assert plan.city == "Los Angeles"
    assert clarification_for(plan) is None


def test_hotel_groups_and_brands_map_to_companies():
    for query in (
        "hotel groups in Dubai",
        "best hotel brands in Singapore",
        "top hotels in Mumbai",
        "leading resorts in Goa",
        "hospitality companies in London",
        "best restaurants in New York",
    ):
        plan = understand(query)
        assert plan.entity == "company", query
        assert plan.industry, query
        assert clarification_for(plan) is None


def test_explicit_job_noun_wins_over_hotel_domain():
    for query in (
        "hotel jobs in Los Angeles",
        "hotel manager jobs in Dubai",
        "restaurant jobs in Mumbai",
    ):
        plan = understand(query)
        assert plan.entity == "job", query
        assert plan.industry in {"hotel", "restaurant"}, query


def test_hospitality_role_plus_domain_maps_to_professional():
    for query in (
        "hotel managers in Los Angeles",
        "restaurant chefs in Mumbai",
        "resort chefs in Dubai",
    ):
        plan = understand(query)
        assert plan.entity == "professional", query


def test_domain_classifier_does_not_create_hotel_entity():
    result = classify("best hotels in Los Angeles")
    assert result.entity == "company"
    assert result.entity != "hotel"


def test_chat_interpretation_does_not_clarify_hotel_domain():
    intent = interpret("best hotels in Los Angeles", {})
    assert intent.action == "search"
    assert intent.set_entity == "company"
    assert intent.set_location["city"] == "Los Angeles"


def test_company_clarification_still_works_for_truly_vague_query():
    plan = understand("find companies")
    assert plan.entity == "company"
    assert clarification_for(plan) == "What type of company or hospitality business are you looking for?"
