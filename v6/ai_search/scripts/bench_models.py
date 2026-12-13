"""Benchmark Ollama models on the two LLM tasks AI Search uses.

Read-only: real ``search_documents`` for retrieval, an in-memory conversation
store, no writes anywhere. Run on the AI host (it needs Ollama + MongoDB):

    .venv/bin/python -m ai_search.scripts.bench_models qwen3:8b qwen3:4b

Models must already be pulled (``ollama pull <model>`` is a separate,
approved step). Prints one JSON line per call and a summary per model.
"""

from __future__ import annotations

import json
import statistics
import sys
import time

import httpx
import mongomock

from ai_search.app import answers, job_draft
from ai_search.app.config import settings
from ai_search.app.container import build_container

SEARCH_QUERIES = [
    "Find chef jobs in Dubai",
    "Show housekeeping jobs in Qatar",
    "Hotel management companies in Singapore",
    "Suppliers of commercial kitchen equipment",
    "Front office professionals in India",
    "Waiter jobs in London",
]
JOB_REQUESTS = [
    "Post a job for a sous chef in Dubai, full time, 5 years experience, salary AED 9000-11000",
    "I want to hire a front office manager in Doha for a 5 star hotel",
    "Create a job post for a part time barista in London",
]


def call(model: str, messages, schema, max_tokens: int) -> tuple[str, dict]:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "messages": messages,
        "format": schema,
        "options": {
            "temperature": settings.ollama_temperature,
            "top_p": 0.9,
            "num_predict": max_tokens,
            "num_ctx": settings.ollama_num_ctx,
        },
    }
    started = time.perf_counter()
    data = httpx.post(
        settings.ollama_base_url + "/api/chat", json=body, timeout=180
    ).json()
    eval_s = (data.get("eval_duration") or 1) / 1e9
    return (data.get("message") or {}).get("content") or "", {
        "total_s": round(time.perf_counter() - started, 2),
        "eval_tokens": data.get("eval_count"),
        "tok_per_s": round((data.get("eval_count") or 0) / eval_s, 1),
    }


def main(models: list[str]) -> None:
    container = build_container(chat_collection=mongomock.MongoClient().db.chat)
    for model in models:
        rows = []
        call(model, [{"role": "user", "content": "hi"}], answers.ANSWER_SCHEMA, 8)  # load
        for q in SEARCH_QUERIES:
            turn = container.chat.prepare(message=q, conversation_id=None, limit=5)
            if not turn.llm_messages:
                continue
            text, m = call(model, turn.llm_messages, answers.ANSWER_SCHEMA, turn.max_tokens)
            parsed = answers.validate_response(
                text, allowed_urls=turn.allowed_urls, allowed_counts=turn.allowed_counts
            )
            m.update(model=model, task="answer", q=q, valid=parsed is not None,
                     answer=(parsed or {}).get("answer", "")[:200])
            rows.append(m)
            print(json.dumps(m, ensure_ascii=False), flush=True)
        for q in JOB_REQUESTS:
            text, m = call(model, job_draft.build_messages(q), job_draft.DRAFT_SCHEMA, 600)
            draft = job_draft.parse_llm_draft(text)
            m.update(model=model, task="job_draft", q=q, valid=bool(draft and draft["job_title"]),
                     title=(draft or {}).get("job_title"))
            rows.append(m)
            print(json.dumps(m, ensure_ascii=False), flush=True)
        for task in ("answer", "job_draft"):
            r = [x for x in rows if x["task"] == task]
            if r:
                print(json.dumps({
                    "summary": model, "task": task, "n": len(r),
                    "valid": sum(x["valid"] for x in r),
                    "avg_s": round(statistics.mean(x["total_s"] for x in r), 2),
                    "max_s": max(x["total_s"] for x in r),
                    "tok_per_s": round(statistics.mean(x["tok_per_s"] for x in r), 1),
                }), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or [settings.ollama_chat_model])
