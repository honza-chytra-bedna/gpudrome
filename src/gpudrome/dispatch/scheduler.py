# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Admission order for the request lane. Pure: no I/O, the clock is injected.

It orders **waiting** requests only. There is deliberately no operation that
pauses, evicts or times out an admitted one — a held request becomes a timeout on
the client's side, and a benchmark records that as the model's move (seen
2026-11-28).
"""

import itertools
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from gpudrome.dispatch.config import DispatchConfig


@dataclass(eq=False)
class Ticket:
    cls: str
    priority: int
    seq: int
    enqueued_at: float
    admitted_at: float | None = None
    # Fixed at admission, so a config edit cannot unbalance the slot counts.
    interactive: bool = False
    # sha256 of the job lease the request was sent under, if any.
    lease: str | None = None
    # Called once, on admission.
    on_admit: Callable[[], None] = field(default=lambda: None)

    @property
    def wait_s(self) -> float:
        return 0.0 if self.admitted_at is None else self.admitted_at - self.enqueued_at


class Scheduler:
    """Per-class FIFO queues in front of ``capacity`` slots."""

    def __init__(
        self,
        config: Callable[[], DispatchConfig],
        clock: Callable[[], float],
        gate: Callable[[Ticket], bool] = lambda _ticket: True,
        limit: Callable[[], int | None] = lambda: None,
    ) -> None:
        """*gate* says whether a waiting request may be admitted at all just now,
        and *limit* caps how many may be admitted at once (the job lane's holds,
        §4.9). Neither is ever applied to an admitted request."""
        self._config = config
        self._clock = clock
        self._gate = gate
        self._limit = limit
        self._seq = itertools.count()
        self._queues: dict[str, deque[Ticket]] = {}
        self._active: set[Ticket] = set()
        # Until the engine says otherwise, assume the smallest server.
        self.capacity = 1
        self._last_shared_admit = -math.inf

    # -- views ---------------------------------------------------------------

    def depth(self, cls: str) -> int:
        return len(self._queues.get(cls, ()))

    def active(self, cls: str | None = None) -> int:
        return sum(1 for t in self._active if cls is None or t.cls == cls)

    def reserved(self) -> int:
        return min(self._config().reserved_interactive_slots, self.capacity - 1)

    def admitted(self) -> list[Ticket]:
        return list(self._active)

    def waiting(self) -> list[Ticket]:
        return [t for queue in self._queues.values() for t in queue]

    # -- transitions ---------------------------------------------------------

    def set_capacity(self, slots: int) -> None:
        self.capacity = max(1, slots)
        self._admit_ready()

    def refresh(self) -> None:
        """Admit whatever may go now: call when the gate or limit may have changed."""
        self._admit_ready()

    def submit(
        self,
        cls: str,
        priority: int,
        on_admit: Callable[[], None] | None = None,
        lease: str | None = None,
    ) -> Ticket:
        ticket = Ticket(
            cls=cls,
            priority=priority,
            seq=next(self._seq),
            enqueued_at=self._clock(),
            lease=lease,
        )
        if on_admit is not None:
            ticket.on_admit = on_admit
        self._queues.setdefault(cls, deque()).append(ticket)
        self._admit_ready()
        return ticket

    def finish(self, ticket: Ticket) -> None:
        """The request is over, however it ended: free its slot, or leave the queue."""
        if ticket in self._active:
            self._active.remove(ticket)
        else:
            queue = self._queues.get(ticket.cls)
            if queue is None or ticket not in queue:
                return
            queue.remove(ticket)
        self._admit_ready()

    # -- selection -----------------------------------------------------------

    def _effective(self, ticket: Ticket, now: float, config: DispatchConfig) -> int:
        top = config.interactive_max_priority
        if ticket.priority <= top:
            return ticket.priority
        gained = int((now - ticket.enqueued_at) // config.aging_step_s)
        return max(top + 1, ticket.priority - gained)

    def _pick(self, now: float) -> Ticket | None:
        config = self._config()
        shared_busy = sum(1 for t in self._active if not t.interactive)
        shared_free = shared_busy < self.capacity - self.reserved()
        # Within a class the oldest the gate lets through is the most aged: only
        # those compete.
        heads = (next(filter(self._gate, q), None) for q in self._queues.values())
        eligible = [
            t
            for t in heads
            if t is not None and (t.priority <= config.interactive_max_priority or shared_free)
        ]
        if not eligible:
            return None

        def order(t: Ticket) -> tuple[int, int]:
            return (self._effective(t, now, config), t.seq)

        starving = [
            t
            for t in eligible
            if t.priority > config.interactive_max_priority
            and now - max(t.enqueued_at, self._last_shared_admit) >= config.starve_after_s
        ]
        # Transcription (P0) is never overtaken, not even by a starving request.
        if starving and all(t.priority > 0 for t in eligible):
            return min(starving, key=order)
        return min(eligible, key=order)

    def _ceiling(self) -> int:
        limit = self._limit()
        return self.capacity if limit is None else min(self.capacity, max(1, limit))

    def _admit_ready(self) -> None:
        while len(self._active) < self._ceiling():
            now = self._clock()
            ticket = self._pick(now)
            if ticket is None:
                return
            self._queues[ticket.cls].remove(ticket)
            ticket.admitted_at = now
            ticket.interactive = ticket.priority <= self._config().interactive_max_priority
            if not ticket.interactive:
                self._last_shared_admit = now
            self._active.add(ticket)
            ticket.on_admit()
