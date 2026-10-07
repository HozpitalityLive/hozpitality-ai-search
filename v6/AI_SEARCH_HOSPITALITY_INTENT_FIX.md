# Hozpitality AI Search — Hospitality Intent Fix

## What changed

Hozpitality has no hotel/accommodation entity. Hospitality terms are treated as
industry/domain context for the `company` entity.

### Expected behavior

- `best hotels in Los Angeles` -> `company`, industry=`hotels`, city=`Los Angeles`
- `hotel groups in Dubai` -> `company`, industry=`hotel`, city=`Dubai`
- `best hotel brands in Singapore` -> `company`, industry=`hotel`
- `top restaurants in Mumbai` -> `company`, industry=`restaurants`
- `hospitality companies in London` -> `company`, industry=`hospitality`
- `hotel jobs in Los Angeles` -> `job`, industry=`hotel`
- `hotel manager jobs in Dubai` -> `job`, industry=`hotel`
- `hotel managers in Los Angeles` -> `professional`, industry=`hotel`
- `resort chefs in Dubai` -> `professional`, industry=`resort`

Explicit module nouns (`jobs`, `professionals`, `companies`, etc.) always win.
Hospitality domain words never create a new `hotel` entity.

## Clarification behavior

Domain-specific searches such as `best hotels in Los Angeles` no longer trigger
a generic clarification. Truly vague requests such as `find companies` still
ask what type of company/business the user wants.

## Files changed

- `ai_search/app/intent.py`
- `ai_search/app/query_understanding.py`
- `ai_search/app/llm.py`
- `ai_search/tests/test_hospitality_domain_intent.py`

## Validation

All changed Python files pass `py_compile`. Direct parser checks passed for the
regression cases above. The repository's full pytest suite could not be started
in this environment because the uploaded project's test dependency `mongomock`
is not installed.
