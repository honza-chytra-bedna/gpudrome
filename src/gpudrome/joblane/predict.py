# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Predicted finish under each queue mode (§4.9): a measured
processor-sharing model, run over the queue's real order.

It assumes no preemption and open windows, and its rates are decode-heavy: NOT
yet valid for prompt-heavy jobs (the per-job-type measurement is pending).
A job with no measured rate predicts ``None``, never a made-up number.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from gpudrome.joblane.policy import Capacity
from gpudrome.joblane.spec import Mode

# tok/s per request at N concurrent, Gemma-26B q4kxl, 2026-11-28 21:36-21:44.
# N = 3 is interpolated, NOT measured.
PER_REQUEST: dict[int, float] = {1: 44.6, 2: 36.9, 3: (36.9 + 24.6) / 2, 4: 24.6}


# Float residue below this many seconds of work counts as finished.
DONE_S = 1e-6


def speed(concurrent: int) -> float:
    """Each request's speed with *concurrent* running, relative to running alone."""
    measured = max(PER_REQUEST)
    if concurrent > measured:
        # No data: hold total throughput flat.
        return PER_REQUEST[measured] * measured / concurrent / PER_REQUEST[1]
    return PER_REQUEST[max(1, concurrent)] / PER_REQUEST[1]


@dataclass(frozen=True)
class SimJob:
    job_id: str
    priority: int
    # Seconds of work left at single-stream speed; None = never measured.
    work_s: float | None
    exclusive: bool = False
    slots: int = 1


def _active(queue: Sequence[SimJob], capacity: Capacity, mode: Mode) -> list[tuple[SimJob, int]]:
    if mode is Mode.SERIAL:
        return [(queue[0], 1)]
    unreserved = capacity.slots - capacity.reserved
    chosen: list[tuple[SimJob, int]] = []
    used = shared = 0
    for job in queue:
        if job.exclusive:
            if not chosen:
                return [(job, min(job.slots, unreserved))]
            break
        free = capacity.slots - used
        if job.priority > capacity.interactive_max_priority:
            free = min(free, capacity.slots - capacity.reserved - shared)
        if free < 1:
            continue
        slots = min(job.slots, free)
        chosen.append((job, slots))
        used += slots
        shared += slots if job.priority > capacity.interactive_max_priority else 0
    return chosen


def finish_in(queue: Sequence[SimJob], capacity: Capacity, mode: Mode) -> dict[str, float | None]:
    """Seconds from now until each job ends, for *queue* in the order it would
    be served (running jobs first)."""
    result: dict[str, float | None] = {job.job_id: None for job in queue}
    left = {job.job_id: job.work_s for job in queue if job.work_s is not None}
    pending = list(queue)
    elapsed = 0.0
    while pending:
        active = _active(pending, capacity, mode)
        # Once an unmeasured job holds a slot, nothing after it can be timed.
        if not active or any(job.job_id not in left for job, _ in active):
            break
        pace = speed(sum(slots for _, slots in active))
        step = min(left[job.job_id] / (slots * pace) for job, slots in active)
        elapsed += step
        for job, slots in active:
            left[job.job_id] -= step * slots * pace
            if left[job.job_id] <= DONE_S:
                result[job.job_id] = elapsed
                pending.remove(job)
    return result
