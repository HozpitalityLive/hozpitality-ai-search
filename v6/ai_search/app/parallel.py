"""Run independent MongoDB reads at the same time.

Two pools, because a module search (outer) itself runs several reads (inner):
sharing one pool could leave every worker waiting for the others.
"""

from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence

_reads = ThreadPoolExecutor(max_workers=8, thread_name_prefix="search-read")
_modules = ThreadPoolExecutor(max_workers=6, thread_name_prefix="search-module")


def _run(pool: ThreadPoolExecutor, calls: Sequence[Callable[[], Any]]) -> list[Any]:
    if len(calls) == 1:
        return [calls[0]()]
    # The context carries the request id and the timing totals.
    futures = [pool.submit(contextvars.copy_context().run, call) for call in calls]
    return [future.result() for future in futures]


def reads(calls: Sequence[Callable[[], Any]]) -> list[Any]:
    return _run(_reads, calls)


def modules(calls: Sequence[Callable[[], Any]]) -> list[Any]:
    return _run(_modules, calls)
