"""Locate-time baseline for issue #843: how long each strategy takes, per locator kind.

Times every strategy call by wrapping ``strategies._run_locate`` for the length of a run,
so no product code changes.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator, Literal, NamedTuple

from optics_framework.common import strategies


class Sample(NamedTuple):
    kind: str
    repeat: int
    strategy: str
    outcome: Literal["hit", "miss", "error"]
    seconds: float


class Row(NamedTuple):
    kind: str
    strategy: str
    n: int
    hits: int
    p50: float
    p95: float
    spread: float


@contextmanager
def record(samples: list[Sample], kind: str, repeat: int) -> Iterator[None]:
    original = strategies._run_locate

    def timed(strategy, element, index, aoi):
        start = time.perf_counter()
        outcome = "error"
        try:
            result = original(strategy, element, index, aoi)
            outcome = "miss" if result is None else "hit"
            return result
        finally:
            samples.append(Sample(kind, repeat, type(strategy).__name__, outcome, time.perf_counter() - start))

    strategies._run_locate = timed
    try:
        yield
    finally:
        strategies._run_locate = original


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)), 1) - 1]


def _row(kind: str, strategy: str, values: list[float], hits: int) -> Row:
    p50 = _percentile(values, 50)
    spread = (max(values) - min(values)) / p50 if p50 else 0.0
    return Row(kind, strategy, len(values), hits, p50, _percentile(values, 95), spread)


def summarize(samples: list[Sample]) -> list[Row]:
    by_strategy: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    totals: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for s in samples:
        by_strategy[(s.kind, s.strategy)].append(s)
        totals[s.kind][s.repeat] += s.seconds
    rows = []
    for kind in sorted(totals):
        for (k, strategy), group in sorted(by_strategy.items()):
            if k == kind:
                rows.append(_row(kind, strategy, [s.seconds for s in group], sum(s.outcome == "hit" for s in group)))
        rows.append(_row(kind, "TOTAL", list(totals[kind].values()), 0))
    return rows
