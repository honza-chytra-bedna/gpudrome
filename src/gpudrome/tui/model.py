# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""What the board shows, and the judgements made about it. Pure: no I/O, no clock.

``None`` always means *the server did not say*, and stays visibly unknown on the
screen: an unreachable request lane is never "idle", a missing rate is never 0.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ACTIVE_STATES = ("running", "yielding", "draining")
FINISHED_STATES = ("done", "failed", "cancelled")
# P0 transcription and P1 interactive come before any bump.
TOP_PRIORITY = 1
HOT_GPU_C = 85
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class Bump:
    by: str | None = None
    at: float | None = None
    until: float | None = None  # the safety cap
    why: str | None = None


@dataclass(frozen=True)
class Event:
    """One row of the job lane's ledger, as far as the board cares."""

    id: int
    kind: str
    job_id: str | None = None
    actor: str | None = None

    def announcement(self) -> str | None:
        """What to tell the operator: only changes somebody made to the order."""
        if self.job_id is None:
            return None
        by = f" by {self.actor}" if self.actor else ""
        said = {
            "bump": f"{self.job_id} was bumped{by}",
            "unbump": f"the bump of {self.job_id} was undone{by}",
            "bump-expired": f"the bump of {self.job_id} reached its safety cap",
        }
        return said.get(self.kind)


@dataclass(frozen=True)
class Window:
    days: tuple[int, ...]
    start: str
    end: str
    tz: str

    def label(self) -> str:
        days = sorted(self.days)
        if days == list(range(7)):
            when = "daily"
        elif len(days) > 1 and days == list(range(days[0], days[-1] + 1)):
            when = f"{DAYS[days[0]]}-{DAYS[days[-1]]}"
        else:
            when = ",".join(DAYS[d] for d in days)
        # The window's own zone, which need not be the one the clock shows.
        return f"{when} {self.start}-{self.end} {self.tz.rsplit('/', 1)[-1]}"

    def next_opening(self, now: float) -> float | None:
        try:
            zone = ZoneInfo(self.tz)
            hour, minute = (int(part) for part in self.start.split(":"))
            local = datetime.fromtimestamp(now, zone)
            for ahead in range(8):
                day = local + timedelta(days=ahead)
                opens = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
                if opens.weekday() in self.days and opens.timestamp() > now:
                    return opens.timestamp()
        except (ZoneInfoNotFoundError, ValueError):
            return None
        return None


@dataclass(frozen=True)
class Job:
    id: str
    owner: str
    type: str
    state: str
    cls: str
    priority: int
    wait_reason: str | None = None
    exclusive: bool = False
    sealed: bool = False
    counters_only: bool = False
    ref: str | None = None
    description: str | None = None
    total: int | None = None
    ok: int = 0
    failed: int = 0
    claimed: int = 0
    profile: str | None = None
    slots: int | None = None
    yield_reason: str | None = None
    windows: tuple[Window, ...] = ()
    created_at: float = 0.0
    finished_at: float | None = None
    eta: float | None = None
    position: int | None = None  # the server's own order of the waiting jobs
    items_per_h: float | None = None
    tok_s: float | None = None
    bump: Bump | None = None

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def queued(self) -> bool:
        return not self.active and self.state not in FINISHED_STATES

    @property
    def processed(self) -> int:
        return self.ok + self.failed

    @property
    def pct(self) -> int | None:
        if not self.total:
            return None
        return min(100, 100 * self.processed // self.total)

    @property
    def planned(self) -> bool:
        return self.queued and self.wait_reason == "outside-window"

    def next_opening(self, now: float) -> float | None:
        found = [t for w in self.windows if (t := w.next_opening(now)) is not None]
        return min(found, default=None)

    def bump_refusal(self) -> str | None:
        """Why bumping makes no sense; the server has the last word on the rest."""
        if self.state in FINISHED_STATES:
            return "the job is finished"
        if self.bump is not None:
            return "already bumped (u undoes it)"
        if self.priority <= TOP_PRIORITY:
            return "P0 and P1 already come before any bumped job"
        return None


@dataclass(frozen=True)
class Queue:
    jobs: tuple[Job, ...] = ()
    effective_mode: str = "parallel"
    slots: int | None = None
    reserved: int | None = None
    pinned: bool = False

    def find(self, job_id: str) -> Job | None:
        return next((j for j in self.jobs if j.id == job_id), None)

    def running(self) -> list[Job]:
        return sorted((j for j in self.jobs if j.active), key=lambda j: (j.priority, j.created_at))

    def next_up(self) -> list[Job]:
        """Queued jobs not waiting for a window, in the server's order
        (``position``). Without it: P0/P1, then bumped (latest first), then the
        rest by class and age. Held ones last."""

        def order(job: Job) -> tuple[bool, bool, int, int, int, float, float]:
            bumped = job.bump is not None
            tier = 0 if job.priority <= TOP_PRIORITY else 1 if bumped else 2
            # The latest bump is the front of the queue.
            latest = -(job.bump.at or 0.0) if job.bump else 0.0
            return (
                job.position is None,
                job.state == "held",
                job.position or 0,
                tier,
                job.priority,
                latest,
                job.created_at,
            )

        return sorted((j for j in self.jobs if j.queued and not j.planned), key=order)

    def planned(self, now: float) -> list[Job]:
        far = float("inf")
        return sorted(
            (j for j in self.jobs if j.planned),
            key=lambda j: (j.next_opening(now) or far, j.priority, j.created_at),
        )


@dataclass(frozen=True)
class Gpu:
    name: str = "GPU"
    util: float | None = None
    temp: float | None = None
    power: float | None = None
    power_max: float | None = None
    mem_used_mib: float | None = None
    mem_total_mib: float | None = None


@dataclass(frozen=True)
class Telemetry:
    gpus: tuple[Gpu, ...] | None = None  # None: the server reports no GPU
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Sample:
    ts: float
    gpus: tuple[Gpu, ...] | None  # None: the GPU did not answer, drawn as a gap


@dataclass(frozen=True)
class ClassTraffic:
    name: str
    priority: int | None
    active: int
    waiting: int
    wait_p95_s: float | None = None


@dataclass(frozen=True)
class Traffic:
    classes: tuple[ClassTraffic, ...] = ()
    ledger_errors: int = 0

    @property
    def active(self) -> int:
        return sum(c.active for c in self.classes)

    @property
    def waiting(self) -> int:
        return sum(c.waiting for c in self.classes)

    def live(self) -> list[ClassTraffic]:
        busy = (c for c in self.classes if c.active or c.waiting)
        return sorted(busy, key=lambda c: (c.priority is None, c.priority or 0, c.name))


@dataclass(frozen=True)
class Alert:
    bad: bool
    text: str


@dataclass
class Board:
    """The last good answer of each feed, and what is wrong with each."""

    queue: Queue | None = None
    queue_at: float | None = None
    telemetry: Telemetry | None = None
    traffic: Traffic | None = None
    history: tuple[Sample, ...] = ()
    history_step_s: float = 5.0
    server_history: bool = False
    errors: dict[str, str] = field(default_factory=dict)
    events_live: bool = False

    @property
    def stale(self) -> bool:
        return "queue" in self.errors

    def headline(self) -> str:
        """The one sentence over NOW. Request traffic alone is never "idle"."""
        queue = self.queue
        if queue is None:
            return "no data yet"
        running = queue.running()
        traffic = None if "traffic" in self.errors else self.traffic
        if not running:
            if traffic is None:
                return "no jobs running · request traffic unknown"
            if traffic.active or traffic.waiting:
                of = f" of {queue.slots} slots" if queue.slots else " live"
                return f"busy · requests only · {traffic.active}{of}"
            return "idle"
        if any(j.exclusive for j in running):
            return "exclusive · no other job may run"
        n = len(running)
        kept = f" · {queue.reserved} slot kept for interactive" if queue.reserved else ""
        return f"{queue.effective_mode} · {n} job{'s' if n > 1 else ''}{kept}"

    def alerts(self, clock: tzinfo | None = None) -> list[Alert]:
        found: list[Alert] = []
        if "queue" in self.errors:
            since = ""
            if self.queue_at is not None:
                since = f" Shown: data of {datetime.fromtimestamp(self.queue_at, clock):%H:%M:%S}."
            found.append(Alert(True, f"Queue not refreshing: {self.errors['queue']}.{since}"))
        for feed, name in (("telemetry", "GPU telemetry"), ("traffic", "Request traffic")):
            if feed in self.errors:
                found.append(Alert(False, f"{name} unavailable: {self.errors[feed]}."))
        if self.queue is not None:
            if self.queue.pinned:
                found.append(Alert(False, "The box is pinned: changes are refused."))
            for job in self.queue.jobs:
                if job.state == "failed":
                    found.append(Alert(True, f"Job {job.type} ({job.id}) failed."))
                elif job.queued and (job.wait_reason or "").startswith("profile-"):
                    found.append(Alert(False, f"Job {job.type} waits: {job.wait_reason}."))
        if self.traffic is not None and self.traffic.ledger_errors:
            found.append(Alert(True, f"Request ledger errors: {self.traffic.ledger_errors}."))
        if self.telemetry is not None:
            found += [Alert(False, w) for w in self.telemetry.warnings]
            found += [
                Alert(False, f"{g.name} is at {g.temp:.0f} °C.")
                for g in self.telemetry.gpus or ()
                if g.temp is not None and g.temp >= HOT_GPU_C
            ]
        return sorted(found, key=lambda a: not a.bad)


def columns(  # noqa: PLR0913 — a window, spelled out
    samples: Sequence[Sample],
    index: int,
    attr: str,
    start: float,
    end: float,
    width: int,
    step: float,
) -> list[float | None]:
    """One GPU's one measure over ``start``..``end`` in *width* columns: the peak
    in each, and ``None`` where nothing was measured (a gap stays a gap)."""
    out: list[float | None] = [None] * width
    scale = width / max(end - start, step)
    for sample in samples:
        if sample.gpus is None or index >= len(sample.gpus):
            continue
        value = getattr(sample.gpus[index], attr)
        if value is None or sample.ts > end or sample.ts + step < start:
            continue
        # A sample stands for the step before it, so wider graphs have no holes.
        first = max(0, int((sample.ts - step - start) * scale))
        last = min(width - 1, max(first, math.ceil((sample.ts - start) * scale) - 1))
        for x in range(first, last + 1):
            held = out[x]
            out[x] = value if held is None else max(held, value)
    return out
