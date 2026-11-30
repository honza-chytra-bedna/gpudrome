# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Per-class counters for the request lane. Numbers and class names only."""

import math
from collections import Counter, deque
from typing import Any

from gpudrome.dispatch.scheduler import Scheduler

# Percentiles are over the most recent admissions, not since process start: a
# quiet night must not hide a bad hour.
WAIT_WINDOW = 1000

COUNTERS = ("admitted", "failures", "abandoned", "client_aborts", "rejected")


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile; None with no data (never a made-up zero)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


class Metrics:
    def __init__(self) -> None:
        self._counts: dict[str, Counter[str]] = {}
        self._waits: dict[str, deque[float]] = {}
        # Not per class: the ledger failing, and requests refused before they had one.
        self.ledger_errors = 0
        self.unclassified_rejected = 0

    def count(self, cls: str, what: str) -> None:
        self._counts.setdefault(cls, Counter())[what] += 1

    def admitted(self, cls: str, wait_s: float) -> None:
        self.count(cls, "admitted")
        self._waits.setdefault(cls, deque(maxlen=WAIT_WINDOW)).append(wait_s)

    def snapshot(self, scheduler: Scheduler, classes: dict[str, int]) -> dict[str, Any]:
        rows: dict[str, Any] = {}
        # Configured classes, plus any removed by an edit that still have history.
        for cls in sorted(set(classes) | set(self._counts)):
            counts = self._counts.get(cls, Counter())
            waits = list(self._waits.get(cls, ()))
            rows[cls] = {
                "priority": classes.get(cls),
                "waiting": scheduler.depth(cls),
                "active": scheduler.active(cls),
                "wait_p50_s": percentile(waits, 0.50),
                "wait_p95_s": percentile(waits, 0.95),
                **{name: counts[name] for name in COUNTERS},
            }
        return {
            "slots": scheduler.capacity,
            "reserved_interactive_slots": scheduler.reserved(),
            "active": scheduler.active(),
            "ledger_errors": self.ledger_errors,
            "unclassified_rejected": self.unclassified_rejected,
            "classes": rows,
        }
