# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Who gets a lease, and who is asked to yield. Pure: no I/O, time is passed in.

Order and aging are the request lane's own (its ``Scheduler`` is asked directly),
and the slot bound is its reservation rule: leases of non-interactive jobs never
fill the reserved slot, and neither does an exclusive job of any priority.
A bumped job goes ahead of every non-interactive one.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from gpudrome.dispatch.config import DispatchConfig
from gpudrome.dispatch.scheduler import Scheduler, Ticket
from gpudrome.joblane.spec import Window

# The preemption table (decided 2026-11-28): waiting priority -> running priorities
# it may preempt between items. P1 is never preempted; P2 only by P0.
PREEMPTS: dict[int, frozenset[int]] = {
    0: frozenset({2, 3, 4}),
    1: frozenset({3, 4}),
    2: frozenset({4}),
    3: frozenset({4}),
}


@dataclass(frozen=True)
class Waiting:
    job_id: str
    cls: str
    priority: int
    exclusive: bool
    waiting_since: float
    in_flight: int = 1
    bumped_at: float | None = None


@dataclass(frozen=True)
class Running:
    lease_id: str
    priority: int
    exclusive: bool
    sealed: bool
    slots: int
    granted_at: float
    bumped: bool = False


@dataclass(frozen=True)
class Capacity:
    slots: int
    reserved: int
    interactive_max_priority: int
    serial: bool = False


def preempts(
    waiting_priority: int,
    running: Running,
    *,
    bumped: bool = False,
    interactive_max_priority: int = 1,
) -> bool:
    """May a job of *waiting_priority* make *running* yield? Never a sealed one.

    A *bumped* waiting job may preempt every non-interactive lease, and only an
    interactive waiter may preempt a bumped one."""
    if running.sealed:
        return False
    listed = running.priority in PREEMPTS.get(waiting_priority, frozenset())
    if running.bumped:
        return listed and waiting_priority <= interactive_max_priority
    return listed or (bumped and running.priority > interactive_max_priority)


def rank(waiting: Sequence[Waiting], config: DispatchConfig, now: float) -> list[Waiting]:
    """The order the request lane's scheduler would serve these in: priority,
    aging, anti-starvation. Asked one slot at a time behind a placeholder. Bumped
    jobs then move behind the interactive ones and ahead of all others."""
    clock = [now]
    scheduler = Scheduler(lambda: config, lambda: clock[0])
    current = scheduler.submit("", 0)
    by_ticket: dict[Ticket, Waiting] = {}
    admitted: list[Ticket] = []
    for job in sorted(waiting, key=lambda w: (w.waiting_since, w.job_id)):
        clock[0] = job.waiting_since
        # One queue per job: only queue heads compete, and each job must.
        ticket = scheduler.submit(job.job_id, job.priority)
        ticket.on_admit = lambda t=ticket: admitted.append(t)  # type: ignore[misc]
        by_ticket[ticket] = job
    clock[0] = now
    order: list[Waiting] = []
    while len(order) < len(by_ticket):
        scheduler.finish(current)
        current = admitted[len(order)]
        order.append(by_ticket[current])
    if all(job.bumped_at is None for job in order):
        return order
    return sorted(order, key=lambda w: queue_key(w.priority, w.bumped_at, config))


def queue_key(priority: int, bumped_at: float | None, config: DispatchConfig) -> tuple[int, float]:
    """Interactive first, then bumped (the latest bump in front), then the rest.
    Used with a stable sort: it keeps the given order within a group."""
    if priority <= config.interactive_max_priority:
        return (0, 0.0)
    if bumped_at is not None:
        return (1, -bumped_at)
    return (2, 0.0)


def plan_grants(
    ranked: Sequence[Waiting], running: Sequence[Running], capacity: Capacity
) -> tuple[dict[str, int], dict[str, str]]:
    """``(slots granted by job id, reason waiting by job id)`` for one pass."""
    grants: dict[str, int] = {}
    reasons: dict[str, str] = {}
    top = capacity.interactive_max_priority
    used = sum(r.slots for r in running)
    shared = sum(r.slots for r in running if r.priority > top)
    busy = len(running)
    held = any(r.exclusive for r in running)
    # Set by a running exclusive job, or by one granted earlier in this pass.
    taken = held
    exclusive_pending = False
    for job in ranked:
        free = capacity.slots - used
        if job.exclusive or job.priority > top:
            free = min(free, capacity.slots - capacity.reserved - shared)
        if taken:
            reasons[job.job_id] = "exclusive-running" if held else "exclusive-pending"
        elif exclusive_pending:
            # Nothing may slip in ahead of a waiting exclusive job, or it never
            # finds the GPU empty.
            reasons[job.job_id] = "exclusive-pending"
        elif job.exclusive and busy:
            exclusive_pending = True
            reasons[job.job_id] = "exclusive-pending"
        elif capacity.serial and busy:
            reasons[job.job_id] = "serial-mode"
        elif free < 1:
            reasons[job.job_id] = "no-free-slot"
        else:
            # Exclusive means no other *jobs*, not one request at a time.
            slots = 1 if capacity.serial else min(job.in_flight, free)
            grants[job.job_id] = slots
            used += slots
            shared += slots if job.priority > top else 0
            busy += 1
            taken = job.exclusive
    return grants, reasons


def preemptions(
    ranked: Sequence[Waiting], running: Sequence[Running], capacity: Capacity
) -> dict[str, str]:
    """Leases to ask to yield so that waiting jobs can start: lease id -> reason.

    Recomputed from scratch each time, so a preemptor that goes away takes its
    request with it. For each waiting job: take away the least urgent, newest
    leases it may preempt until it would be granted; if it never would, ask
    nobody.
    """
    victims: dict[str, str] = {}
    for job in ranked:
        remaining = [r for r in running if r.lease_id not in victims]
        if job.job_id in plan_grants(ranked, remaining, capacity)[0]:
            continue
        bumped = job.bumped_at is not None
        candidates = sorted(
            (
                r
                for r in remaining
                if preempts(
                    job.priority,
                    r,
                    bumped=bumped,
                    interactive_max_priority=capacity.interactive_max_priority,
                )
            ),
            key=lambda r: (-r.priority, -r.granted_at, r.lease_id),
        )
        taken: list[Running] = []
        for victim in candidates:
            taken.append(victim)
            left = [r for r in remaining if r not in taken]
            if job.job_id in plan_grants(ranked, left, capacity)[0]:
                # Drop any victim the grant turns out not to need.
                for spare in list(taken):
                    kept = [r for r in remaining if r not in taken or r == spare]
                    if job.job_id in plan_grants(ranked, kept, capacity)[0]:
                        taken.remove(spare)
                reason = "preempted-by-bump" if bumped else "preempted"
                victims.update({r.lease_id: reason for r in taken})
                break
    return victims


def serial_excess(running: Sequence[Running], interactive_max_priority: int = 1) -> list[str]:
    """In serial mode all but one lease go; sealed ones are never asked. The one
    kept: sealed, else interactive, else bumped, else the most urgent."""
    if len(running) <= 1:
        return []
    keep = min(
        running,
        key=lambda r: (
            not r.sealed,
            r.priority > interactive_max_priority,
            not r.bumped,
            r.priority,
            r.granted_at,
            r.lease_id,
        ),
    )
    return [r.lease_id for r in running if r != keep and not r.sealed]


def window_open(windows: Sequence[Window], now: float) -> bool:
    """No windows means any time."""
    if not windows:
        return True
    for window in windows:
        local = datetime.fromtimestamp(now, ZoneInfo(window.tz))
        clock = local.strftime("%H:%M")
        today = local.weekday()
        yesterday = (local - timedelta(days=1)).weekday()
        if window.start < window.end:
            if today in window.days and window.start <= clock < window.end:
                return True
        elif (today in window.days and clock >= window.start) or (
            yesterday in window.days and clock < window.end
        ):
            return True
    return False
