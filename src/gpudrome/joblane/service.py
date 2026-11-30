# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The job lane's operations (§4.9). One instance, in the manager process.

Workers pull; the manager never calls them and cannot stop them. What it controls
is what it answers: a lease, a claim, a commit. So "cut off" means every further
call is refused, and a request already in flight is never touched.

Every operation first looks at the box (engine slots, what is loaded, pinned, the
request lane), then does its work in one transaction: expire dead leases, revoke
overdue ones, decide who is asked to yield, then the call itself.
"""

import hashlib
import json
import logging
import secrets
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from gpudrome import engine, pinned
from gpudrome.dispatch import hold as holds
from gpudrome.dispatch.config import ConfigFile, DispatchConfig
from gpudrome.dispatch.scheduler import Scheduler
from gpudrome.joblane import policy, predict
from gpudrome.joblane.spec import (
    JobType,
    JobTypesFile,
    Mode,
    Privacy,
    Sharing,
    Submission,
    Window,
)
from gpudrome.joblane.store import LIVE, Row, Store, Tx
from gpudrome.settings import Settings

log = logging.getLogger(__name__)

# A queued job competes for slots only while a worker is asking for them: a job
# nobody is waiting on must not hold the GPU empty or preempt anyone.
POLL_TTL_S = 30.0
RETRY_AFTER_S = 5
PROBE_TTL_S = 5.0
PROBE_TIMEOUT_S = 2.0
# Finished jobs stay on the board this long.
RECENT_S = 24 * 3600.0
HISTORY_ITEMS = 500

ENDED = ("done", "failed", "cancelled")

# A job's rate is measured over this many of its latest commits.
RATE_ITEMS = 20

# A lease with the facts of its job beside it.
_LEASES = (
    "SELECT l.*, j.priority, j.exclusive, j.sealed, j.cancel_requested, j.spec,"
    " j.image_id, j.owner, b.at AS bumped_at FROM leases l JOIN jobs j ON j.id = l.job_id"
    " LEFT JOIN bumps b ON b.job_id = l.job_id"
)


class JobLaneError(RuntimeError):
    """A refusal, with the HTTP status and a fixed code. Never carries input."""

    def __init__(self, status: int, code: str, detail: str | None = None) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Pin:
    """What is running under a profile name right now."""

    spec_sha: str
    image_id: str | None


@dataclass(frozen=True)
class Box:
    """The facts one operation is judged against."""

    now: float
    config: DispatchConfig
    slots: int | None
    # None = docker could not be asked; {} = asked, nothing running.
    running: dict[str, Pin] | None
    pinned: bool
    ack: holds.Ack | None


@dataclass(frozen=True)
class BoardFacts:
    """What every job on one board read is judged against."""

    now: float
    effective_mode: Mode
    predicted: dict[str, dict[str, float | None]]
    positions: dict[str, int]


def probe_slots(upstream_url: str) -> int | None:
    """The engine's ``total_slots``, or None when it cannot be asked."""
    try:
        response = httpx.get(
            f"{upstream_url.rstrip('/')}/props", timeout=PROBE_TIMEOUT_S, trust_env=False
        )
        response.raise_for_status()
        value = response.json()["total_slots"]
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError) as exc:
        log.warning("slot probe failed: %s", type(exc).__name__)
        return None
    return value if isinstance(value, int) and value > 0 else None


def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def upstream_port(config: DispatchConfig) -> int:
    parts = urlsplit(config.upstream_url)
    return parts.port or (443 if parts.scheme == "https" else 80)


class JobLane:
    def __init__(
        self,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.time,
        slots_probe: Callable[[str], int | None] = probe_slots,
    ) -> None:
        self.settings = settings
        self.clock = clock
        self.store = Store(settings.joblane_db)
        self.types = JobTypesFile(settings.job_types_file)
        self._slots_probe = slots_probe
        self._config: ConfigFile | None = None
        self._probed: tuple[float, int | None, dict[str, Pin] | None] | None = None
        self._lock = threading.RLock()

    # -- the box -------------------------------------------------------------

    def config(self) -> DispatchConfig:
        """The request lane's config: one set of classes and one slot policy."""
        if self._config is None:
            try:
                self._config = ConfigFile(self.settings.dispatch_config_file)
            except (OSError, ValueError) as exc:
                log.error("dispatch config unreadable: %s", type(exc).__name__)
                raise JobLaneError(503, "dispatch-config-invalid") from None
        return self._config.current()

    def _probe(
        self, config: DispatchConfig, now: float
    ) -> tuple[int | None, dict[str, Pin] | None]:
        if self._probed is not None and 0 <= now - self._probed[0] < PROBE_TTL_S:
            return self._probed[1], self._probed[2]
        found = self._slots_probe(config.upstream_url)
        known = [n for n in (config.slots, found) if n is not None]
        slots = min(known) if found is not None else None
        running: dict[str, Pin] | None
        try:
            running = {
                i.name: Pin(i.spec_sha, i.image_id) for i in engine.ps() if i.state == "running"
            }
        except (engine.EngineError, OSError) as exc:
            log.warning("instance probe failed: %s", type(exc).__name__)
            running = None
        # A failed answer is not cached: ask again on the next call.
        self._probed = None if slots is None or running is None else (now, slots, running)
        return slots, running

    def _box(self) -> Box:
        now = self.clock()
        config = self.config()
        slots, running = self._probe(config, now)
        return Box(
            now=now,
            config=config,
            slots=slots,
            running=running,
            pinned=bool(pinned.get(self.settings.pinned_file).get("pinned")),
            ack=holds.read_ack(self.settings.dispatch_ack_file, now),
        )

    @contextmanager
    def _op(self) -> Iterator[tuple[Tx, Box]]:
        """One operation: upkeep, the caller's work, upkeep again, then the hold."""
        with self._lock:
            box = self._box()
            # Upkeep commits on its own: a refused call must not undo an expiry.
            with self.store.tx() as tx:
                self._upkeep(tx, box)
            try:
                with self.store.tx() as tx:
                    yield tx, box
                    self._upkeep(tx, box)
            finally:
                self._write_hold()

    # -- upkeep --------------------------------------------------------------

    def _upkeep(self, tx: Tx, box: Box) -> None:
        self._sweep(tx, box.now)
        self._flag_yields(tx, box)
        self._activate_drained(tx, box)

    def _live(self, tx: Tx) -> list[Row]:
        # LIVE is a literal from the store module, never input.
        sql = f"{_LEASES} WHERE l.state IN {LIVE} ORDER BY l.granted_at"
        return tx.all(sql)

    def _sweep(self, tx: Tx, now: float) -> None:
        for bump in tx.all("SELECT job_id FROM bumps WHERE until <= ?", now):
            tx.run("DELETE FROM bumps WHERE job_id = ?", bump["job_id"])
            tx.event(now, "bump-expired", bump["job_id"])
        for lease in self._live(tx):
            spec = json.loads(lease["spec"])
            if now >= lease["expires_at"]:
                self._end_lease(tx, lease, "expired", now, "expire", "heartbeat-missed")
            elif lease["yield_at"] is not None and now - lease["yield_at"] >= spec["grace_s"]:
                self._end_lease(tx, lease, "revoked", now, "preempt", lease["yield_reason"])

    def _end_lease(  # noqa: PLR0913 — one ledger row's worth of facts
        self, tx: Tx, lease: Row, state: str, now: float, event: str, reason: str | None
    ) -> None:
        """The lease is over: its uncommitted claims free up, its job queues again."""
        tx.run("UPDATE leases SET state = ?, ended_at = ? WHERE id = ?", state, now, lease["id"])
        tx.run("DELETE FROM items WHERE lease_id = ? AND state = 'claimed'", lease["id"])
        tx.event(now, event, lease["job_id"], lease["id"], reason)
        job = tx.one("SELECT state, cancel_requested FROM jobs WHERE id = ?", lease["job_id"])
        if job is None or job["state"] in ENDED:
            return
        if job["cancel_requested"]:
            self._end_job(tx, lease["job_id"], "cancelled", now)
        else:
            # Its wait starts over, and it is not competing until a worker asks.
            tx.run(
                "UPDATE jobs SET state = 'queued', waiting_since = ?, polled_at = NULL,"
                " wait_reason = NULL WHERE id = ?",
                now,
                lease["job_id"],
            )

    def _end_job(self, tx: Tx, job_id: str, state: str, now: float) -> None:
        tx.run(
            "UPDATE jobs SET state = ?, finished_at = ?, wait_reason = NULL WHERE id = ?",
            state,
            now,
            job_id,
        )
        # A bump lasts until its job completes.
        tx.run("DELETE FROM bumps WHERE job_id = ?", job_id)
        tx.event(now, "cancelled" if state == "cancelled" else state, job_id)

    def _pin_problem(self, job: Row, box: Box) -> str | None:
        """Why the loaded engine is not the one *job* is pinned to, if known."""
        if box.running is None:
            return None
        spec = json.loads(job["spec"])
        pin = box.running.get(spec["profile"])
        if pin is None:
            return "profile-not-loaded"
        if pin.spec_sha != spec["profile_sha"]:
            return "profile-changed"
        if job["image_id"] and pin.image_id != job["image_id"]:
            return "profile-changed"
        return None

    def _capacity(self, tx: Tx, box: Box) -> policy.Capacity:
        scheduler = Scheduler(lambda: box.config, self.clock)
        scheduler.capacity = box.slots or 1
        return policy.Capacity(
            slots=scheduler.capacity,
            reserved=scheduler.reserved(),
            interactive_max_priority=box.config.interactive_max_priority,
            serial=self._mode(tx) is Mode.SERIAL,
        )

    def _eligibility(self, job: Row, box: Box) -> str | None:
        """Why *job* cannot start at all right now, whatever the queue says."""
        if box.pinned:
            return "pinned"
        if box.slots is None or box.running is None:
            return "engine-unreachable"
        problem = self._pin_problem(job, box)
        if problem:
            return problem
        spec = json.loads(job["spec"])
        if not policy.window_open(_windows(spec), box.now):
            return "outside-window"
        return None

    def _yields_to_request(self, job: Row, box: Box) -> bool:
        """Is a request waiting at the proxy that may preempt this exclusive job?
        *job* is a job row or a lease row, with ``bumped_at`` beside it."""
        if box.ack is None or box.ack.waiting_min_priority is None:
            return False
        probe = policy.Running(
            "",
            job["priority"],
            True,
            bool(job["sealed"]),
            1,
            0.0,
            bumped=job["bumped_at"] is not None,
        )
        return policy.preempts(
            box.ack.waiting_min_priority,
            probe,
            interactive_max_priority=box.config.interactive_max_priority,
        )

    def _candidates(self, tx: Tx, box: Box) -> list[policy.Waiting]:
        out = []
        for job in tx.all(
            "SELECT j.*, b.at AS bumped_at FROM jobs j LEFT JOIN bumps b ON b.job_id = j.id"
            " WHERE j.state = 'queued' AND j.polled_at IS NOT NULL"
        ):
            if box.now - job["polled_at"] > POLL_TTL_S or self._eligibility(job, box):
                continue
            exclusive = bool(job["exclusive"])
            # It would have to yield the moment it started: do not start it.
            if exclusive and self._yields_to_request(job, box):
                continue
            out.append(
                policy.Waiting(
                    job_id=job["id"],
                    cls=job["class"],
                    priority=job["priority"],
                    exclusive=exclusive,
                    waiting_since=job["waiting_since"],
                    in_flight=json.loads(job["spec"])["request"]["in_flight"],
                    bumped_at=job["bumped_at"],
                )
            )
        return policy.rank(out, box.config, box.now)

    def _flag_yields(self, tx: Tx, box: Box) -> None:
        live = self._live(tx)
        running = [_running(lease) for lease in live]
        capacity = self._capacity(tx, box)
        asked = policy.preemptions(self._candidates(tx, box), running, capacity)
        top = capacity.interactive_max_priority
        surplus = set(policy.serial_excess(running, top)) if capacity.serial else set()
        for lease in live:
            sealed = bool(lease["sealed"])
            window = _windows(json.loads(lease["spec"]))
            problem = self._pin_problem(lease, box)
            # The first three are not preemption: they bind a sealed job too.
            if lease["cancel_requested"]:
                reason: str | None = "cancelled"
            elif problem:
                reason = problem
            elif sealed:
                reason = None
            elif box.pinned:
                reason = "pinned"
            elif not policy.window_open(window, box.now):
                reason = "window-closed"
            elif lease["id"] in surplus:
                reason = "serial-mode"
            elif lease["exclusive"] and self._yields_to_request(lease, box):
                reason = "interactive-waiting"
            else:
                reason = asked.get(lease["id"])
            if reason and lease["yield_at"] is None:
                tx.run(
                    "UPDATE leases SET yield_reason = ?, yield_at = ? WHERE id = ?",
                    reason,
                    box.now,
                    lease["id"],
                )
                tx.event(box.now, "yield", lease["job_id"], lease["id"], reason)
            elif not reason and lease["yield_at"] is not None:
                tx.run(
                    "UPDATE leases SET yield_reason = NULL, yield_at = NULL WHERE id = ?",
                    lease["id"],
                )
                tx.event(box.now, "yield-withdrawn", lease["job_id"], lease["id"])

    def _activate_drained(self, tx: Tx, box: Box) -> None:
        """An exclusive lease starts only once the request lane says it has applied
        the hold and nobody else's request is still in the engine."""
        for lease in tx.all("SELECT * FROM leases WHERE state = 'draining'"):
            ack = box.ack
            if ack is None or ack.hold_id != lease["id"] or ack.others_active:
                continue
            tx.run("UPDATE leases SET state = 'active' WHERE id = ?", lease["id"])
            tx.event(box.now, "lease", lease["job_id"], lease["id"], "drained")

    def _write_hold(self) -> None:
        """Tell the request lane who may be admitted. Derived from committed state
        only, so a rolled-back operation can never leave a hold behind."""
        with self.store.tx() as tx:
            hold: holds.Hold | None = None
            serial = self._mode(tx) is Mode.SERIAL
            for lease in self._live(tx):
                if lease["exclusive"]:
                    expires = lease["expires_at"]
                    if lease["yield_at"] is not None:
                        grace = json.loads(lease["spec"])["grace_s"]
                        expires = min(expires, lease["yield_at"] + grace)
                    width = _width(lease, serial=serial)
                    # Always with an expiry: a dead manager must not block serving.
                    hold = holds.Hold(
                        id=lease["id"],
                        serial=width == 1,
                        slots=width if width > 1 else None,
                        holder_sha256=lease["secret_sha256"],
                        expires_at=expires,
                    )
            if hold is None and serial:
                hold = holds.Hold(id="serial-mode", serial=True)
        holds.write_hold(self.settings.dispatch_hold_file, hold)

    def _mode(self, tx: Tx) -> Mode:
        return Mode(tx.meta("mode") or Mode.PARALLEL)

    # -- owner operations ----------------------------------------------------

    def submit(
        self,
        owner: str,
        body: Submission,
        resolve: Callable[[str], engine.ServiceSpec | None],
    ) -> dict[str, Any]:
        job_type = self.types.current().types.get(body.type)
        if job_type is None:
            raise JobLaneError(422, "unknown-job-type")
        config = self.config()
        cls, priority = _tighten_class(job_type, body.job_class, config)
        privacy = _stricter(job_type.privacy, body.privacy)
        if privacy is Privacy.COUNTERS_ONLY and body.ref is not None:
            raise JobLaneError(422, "ref-refused-for-counters-only")
        if privacy is Privacy.COUNTERS_ONLY and body.description is not None:
            raise JobLaneError(422, "description-refused-for-counters-only")
        if job_type.sharing is Sharing.EXCLUSIVE and body.sharing is Sharing.SHAREABLE:
            raise JobLaneError(422, "cannot-loosen-sharing")
        if job_type.sealed and body.sealed is False:
            raise JobLaneError(422, "cannot-unseal")
        if job_type.windows and body.windows is not None:
            # An intersection would be guesswork; the type's windows are the operator's.
            raise JobLaneError(422, "windows-fixed-by-type")
        spec = resolve(job_type.profile)
        if spec is None:
            raise JobLaneError(422, "profile-not-startable")
        if spec.port != upstream_port(config):
            # Slots and the exclusive hold only exist in front of that engine;
            # another profile needs a swap, which is step 5.
            raise JobLaneError(422, "profile-not-behind-the-dispatcher")
        windows = job_type.windows or body.windows or []
        pinned_spec = {
            "profile": job_type.profile,
            "profile_sha": spec.sha(),
            "image": spec.image,
            "args": list(spec.argv),
            "request": job_type.request.model_dump(),
            "grace_s": job_type.grace_s,
            "heartbeat_ttl_s": job_type.heartbeat_ttl_s,
            "windows": [w.model_dump() for w in windows],
        }
        job_id = f"j-{secrets.token_hex(8)}"
        exclusive = Sharing.EXCLUSIVE in (job_type.sharing, body.sharing)
        with self._op() as (tx, box):
            tx.insert(
                "jobs",
                {
                    "id": job_id,
                    "owner": owner,
                    "type": body.type,
                    "state": "queued",
                    "class": cls,
                    "priority": priority,
                    "exclusive": int(exclusive),
                    "sealed": int(job_type.sealed or bool(body.sealed)),
                    "privacy": privacy.value,
                    "items_total": body.items_total,
                    "ref": body.ref,
                    "spec": json.dumps(pinned_spec),
                    "created_at": box.now,
                    "waiting_since": box.now,
                },
            )
            if body.description is not None:
                tx.insert("descriptions", {"job_id": job_id, "text": body.description})
            tx.event(box.now, "submit", job_id)
            return self._job_view(tx, self._job(tx, job_id))

    def cancel(self, actor: str, job_id: str, *, admin: bool) -> dict[str, Any]:
        with self._op() as (tx, box):
            job = self._job(tx, job_id)
            if not admin and job["owner"] != actor:
                raise JobLaneError(403, "not-your-job")
            if job["state"] not in ENDED and not job["cancel_requested"]:
                tx.run("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", job_id)
                tx.event(box.now, "cancel", job_id)
                if tx.one(f"SELECT 1 FROM leases WHERE job_id = ? AND state IN {LIVE}", job_id):  # noqa: S608
                    # The worker finishes its item first; grace bounds the wait.
                    self._upkeep(tx, box)
                else:
                    self._end_job(tx, job_id, "cancelled", box.now)
            return self._job_view(tx, self._job(tx, job_id))

    def describe(self, actor: str, job_id: str, text: str | None, *, admin: bool) -> dict[str, Any]:
        """Set or erase a job's description. No ledger row: nothing about it may
        outlive an erase."""
        with self._op() as (tx, _box):
            job = self._job(tx, job_id)
            if not admin and job["owner"] != actor:
                raise JobLaneError(403, "not-your-job")
            if text is not None and job["privacy"] == Privacy.COUNTERS_ONLY:
                raise JobLaneError(422, "description-refused-for-counters-only")
            tx.run("DELETE FROM descriptions WHERE job_id = ?", job_id)
            if text is not None:
                tx.insert("descriptions", {"job_id": job_id, "text": text})
            view = self._job_view(tx, job)
        self.store.scrub()
        return view

    # -- admin operations ----------------------------------------------------

    def bump(
        self, actor: str, job_id: str, *, cap_s: float | None = None, why: str | None = None
    ) -> dict[str, Any]:
        """Put a job in front of every non-interactive one until it completes or
        the cap runs out. Bumping it again renews both."""
        limit = self.types.current().bump_cap_s
        cap = limit if cap_s is None else cap_s
        with self._op() as (tx, box):
            job = self._job(tx, job_id)
            if job["state"] in ENDED:
                raise JobLaneError(409, "job-ended")
            if job["cancel_requested"]:
                raise JobLaneError(409, "job-cancelling")
            if cap > limit:
                raise JobLaneError(422, "cap-too-long", f"this box allows {limit:g} s")
            if why is not None and job["privacy"] == Privacy.COUNTERS_ONLY:
                raise JobLaneError(422, "why-refused-for-counters-only")
            tx.run("DELETE FROM bumps WHERE job_id = ?", job_id)
            tx.insert(
                "bumps",
                {
                    "job_id": job_id,
                    "actor": actor,
                    "at": box.now,
                    "until": box.now + cap,
                    "cap_s": cap,
                    "why": why,
                },
            )
            tx.event(box.now, "bump", job_id, reason=why, actor=actor, cap_s=cap)
            self._upkeep(tx, box)
            return self._job_view(tx, self._job(tx, job_id))

    def unbump(self, actor: str, job_id: str) -> dict[str, Any]:
        with self._op() as (tx, box):
            self._job(tx, job_id)
            if tx.one("SELECT 1 FROM bumps WHERE job_id = ?", job_id):
                tx.run("DELETE FROM bumps WHERE job_id = ?", job_id)
                tx.event(box.now, "unbump", job_id, actor=actor)
                self._upkeep(tx, box)
            return self._job_view(tx, self._job(tx, job_id))

    def set_mode(self, mode: Mode) -> dict[str, str]:
        with self._op() as (tx, box):
            if self._mode(tx) is not mode:
                tx.set_meta("mode", mode.value)
                tx.event(box.now, "mode", reason=mode.value)
        return {"mode": mode.value}

    # -- worker operations ---------------------------------------------------

    def lease(self, owner: str, job_id: str) -> dict[str, Any]:
        """Ask for a lease. Asking is also what puts the job in the competition."""
        with self._op() as (tx, box):
            job = self._job(tx, job_id, owner=owner)
            if job["state"] in ENDED:
                return {"status": job["state"]}
            if tx.one(f"SELECT 1 FROM leases WHERE job_id = ? AND state IN {LIVE}", job_id):  # noqa: S608
                raise JobLaneError(409, "lease-held", "this job already has a live lease")
            tx.run("UPDATE jobs SET polled_at = ? WHERE id = ?", box.now, job_id)
            # Being asked for may make this job somebody's preemptor.
            self._upkeep(tx, box)
            reason = self._eligibility(job, box)
            slots = 0
            if reason is None:
                bump = tx.one("SELECT at FROM bumps WHERE job_id = ?", job_id)
                asking = job | {"bumped_at": None if bump is None else bump["at"]}
                if job["exclusive"] and self._yields_to_request(asking, box):
                    reason = "interactive-waiting"
                else:
                    grants, reasons = policy.plan_grants(
                        self._candidates(tx, box),
                        [_running(lease) for lease in self._live(tx)],
                        self._capacity(tx, box),
                    )
                    slots = grants.get(job_id, 0)
                    reason = None if slots else reasons.get(job_id, "no-free-slot")
            if reason is not None:
                tx.run("UPDATE jobs SET wait_reason = ? WHERE id = ?", reason, job_id)
                return {"status": "wait", "reason": reason, "retry_after_s": RETRY_AFTER_S}
            return self._grant(tx, box, job, slots)

    def _grant(self, tx: Tx, box: Box, job: Row, slots: int) -> dict[str, Any]:
        spec = json.loads(job["spec"])
        lease_id = f"l-{secrets.token_hex(8)}"
        secret = secrets.token_urlsafe(24)
        state = "draining" if job["exclusive"] else "active"
        tx.insert(
            "leases",
            {
                "id": lease_id,
                "job_id": job["id"],
                "secret_sha256": _digest(secret),
                "state": state,
                "slots": slots,
                "granted_at": box.now,
                "expires_at": box.now + spec["heartbeat_ttl_s"],
            },
        )
        # The image is pinned at the first lease: a tag can be rebuilt under the
        # same profile sha.
        assert box.running is not None  # noqa: S101 — eligibility just required it
        image_id = job["image_id"] or box.running[spec["profile"]].image_id
        tx.run(
            "UPDATE jobs SET state = 'running', wait_reason = NULL, image_id = ? WHERE id = ?",
            image_id,
            job["id"],
        )
        tx.event(box.now, "drain" if state == "draining" else "lease", job["id"], lease_id)
        return {
            "status": "granted" if state == "active" else "draining",
            "lease_id": lease_id,
            "slots": slots,
            "heartbeat_ttl_s": spec["heartbeat_ttl_s"],
            "grace_s": spec["grace_s"],
            # Send these with every request, to the dispatcher's proxy.
            "request_headers": {"X-Job-Class": job["class"], "X-Job-Lease": secret},
        }

    def heartbeat(self, owner: str, lease_id: str) -> dict[str, Any]:
        with self._op() as (tx, box):
            lease = self._owned_lease(tx, owner, lease_id)
            ttl = json.loads(lease["spec"])["heartbeat_ttl_s"]
            tx.run("UPDATE leases SET expires_at = ? WHERE id = ?", box.now + ttl, lease_id)
            self._upkeep(tx, box)
            return self._lease_view(self._owned_lease(tx, owner, lease_id), box.now)

    def should_yield(self, owner: str, lease_id: str) -> dict[str, Any]:
        """The heartbeat's answer without extending the lease."""
        with self._op() as (tx, box):
            return self._lease_view(self._owned_lease(tx, owner, lease_id), box.now)

    def claim(self, owner: str, lease_id: str, item: str) -> dict[str, Any]:
        """Take the next item. Refused while asked to yield: between items is where
        a worker stops."""
        with self._op() as (tx, box):
            lease = self._owned_lease(tx, owner, lease_id)
            key = tx.item_key(lease["job_id"], item)
            row = tx.one("SELECT * FROM items WHERE job_id = ? AND item = ?", lease["job_id"], key)
            if row is not None and row["state"] != "claimed":
                return {"status": "done"}
            if lease["yield_at"] is not None:
                return {"status": "yield", "reason": lease["yield_reason"]}
            if lease["state"] != "active":
                raise JobLaneError(409, "lease-draining")
            if row is not None:
                return {"status": "claimed"}
            held = tx.one(
                "SELECT COUNT(*) AS n FROM items WHERE lease_id = ? AND state = 'claimed'",
                lease_id,
            )
            # What a revoked worker can have to redo is bounded by its slots.
            if held is not None and held["n"] >= lease["slots"]:
                raise JobLaneError(409, "claim-limit", "commit before claiming more")
            tx.insert(
                "items",
                {
                    "job_id": lease["job_id"],
                    "item": key,
                    "lease_id": lease_id,
                    "state": "claimed",
                    "claimed_at": box.now,
                },
            )
            return {"status": "claimed"}

    def commit(  # noqa: PLR0913 — the commit body, spelled out
        self,
        owner: str,
        lease_id: str,
        item: str,
        *,
        ok: bool = True,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
    ) -> dict[str, Any]:
        """Record an item as processed. Idempotent by item id: a repeat changes
        nothing. All of it is one transaction."""
        with self._op() as (tx, box):
            lease = self._owned_lease(tx, owner, lease_id)
            job_id = lease["job_id"]
            key = tx.item_key(job_id, item)
            row = tx.one("SELECT * FROM items WHERE job_id = ? AND item = ?", job_id, key)
            if row is not None and row["state"] != "claimed":
                return {"status": "duplicate"}
            if row is None or row["lease_id"] != lease_id:
                raise JobLaneError(409, "not-claimed")
            # An answer from a different engine is not this job's answer.
            if self._pin_problem(lease, box) == "profile-changed":
                raise JobLaneError(409, "profile-changed")
            together = tx.one(
                f"SELECT COALESCE(SUM(slots), 0) AS n FROM leases WHERE state IN {LIVE}"  # noqa: S608
            )
            tx.run(
                "UPDATE items SET state = ?, committed_at = ?, duration_s = ?, concurrency = ?,"
                " tokens_in = ?, tokens_out = ? WHERE job_id = ? AND item = ?",
                "ok" if ok else "failed",
                box.now,
                box.now - row["claimed_at"],
                together["n"] if together else 1,
                tokens_in,
                tokens_out,
                job_id,
                key,
            )
            ttl = json.loads(lease["spec"])["heartbeat_ttl_s"]
            tx.run("UPDATE leases SET expires_at = ? WHERE id = ?", box.now + ttl, lease_id)
            tx.event(box.now, "commit", job_id, lease_id, None if ok else "item-failed")
            return {"status": "committed"}

    def release(self, owner: str, lease_id: str) -> dict[str, Any]:
        """Give the lease back (the answer to a yield). The job queues again."""
        with self._op() as (tx, box):
            lease = self._owned_lease(tx, owner, lease_id)
            self._end_lease(tx, lease, "released", box.now, "release", lease["yield_reason"])
            return {"status": self._job(tx, lease["job_id"])["state"]}

    def finish(self, owner: str, lease_id: str, *, failed: bool = False) -> dict[str, Any]:
        """The worker declares the job complete, or beyond saving."""
        with self._op() as (tx, box):
            lease = self._owned_lease(tx, owner, lease_id)
            job = self._job(tx, lease["job_id"])
            if not failed:
                counts = self._counts(tx, job["id"])
                if counts["claimed"]:
                    raise JobLaneError(409, "claims-outstanding")
                processed = counts["ok"] + counts["failed"]
                if job["items_total"] is not None and processed < job["items_total"]:
                    raise JobLaneError(409, "items-remaining")
            tx.run("DELETE FROM items WHERE lease_id = ? AND state = 'claimed'", lease_id)
            tx.run(
                "UPDATE leases SET state = ?, ended_at = ? WHERE id = ?",
                "done",
                box.now,
                lease_id,
            )
            self._end_job(tx, job["id"], "failed" if failed else "done", box.now)
            return {"status": "failed" if failed else "done"}

    # -- lookups -------------------------------------------------------------

    def _job(self, tx: Tx, job_id: str, owner: str | None = None) -> Row:
        job = tx.one("SELECT * FROM jobs WHERE id = ?", job_id)
        if job is None:
            raise JobLaneError(404, "no-such-job")
        if owner is not None and job["owner"] != owner:
            raise JobLaneError(403, "not-your-job")
        return job

    def _owned_lease(self, tx: Tx, owner: str, lease_id: str) -> Row:
        lease = tx.one(f"{_LEASES} WHERE l.id = ?", lease_id)
        if lease is None or lease["owner"] != owner:
            raise JobLaneError(404, "no-such-lease")
        if lease["state"] not in ("draining", "active"):
            # Revoked, expired or over: every further call from it is refused.
            raise JobLaneError(409, f"lease-{lease['state']}")
        return lease

    def _counts(self, tx: Tx, job_id: str) -> dict[str, int]:
        counts = {"ok": 0, "failed": 0, "claimed": 0}
        for row in tx.all(
            "SELECT state, COUNT(*) AS n FROM items WHERE job_id = ? GROUP BY state", job_id
        ):
            counts[row["state"]] = row["n"]
        return counts

    def _lease_view(self, lease: Row, now: float) -> dict[str, Any]:
        deadline = None
        if lease["yield_at"] is not None:
            grace = json.loads(lease["spec"])["grace_s"]
            deadline = max(0.0, lease["yield_at"] + grace - now)
        return {
            "state": lease["state"],
            "slots": lease["slots"],
            "should_yield": lease["yield_at"] is not None,
            "reason": lease["yield_reason"],
            "deadline_s": deadline,
        }

    # -- views ---------------------------------------------------------------

    def _job_view(self, tx: Tx, job: Row) -> dict[str, Any]:
        """Counters and enums only: safe for a board, whatever the job's privacy."""
        spec = json.loads(job["spec"])
        counts = self._counts(tx, job["id"])
        lease = tx.one(f"SELECT * FROM leases WHERE job_id = ? AND state IN {LIVE}", job["id"])  # noqa: S608
        state = job["state"]
        if lease is not None:
            if lease["yield_at"] is not None:
                state = "yielding"
            elif lease["state"] == "draining":
                state = "draining"
        bump = tx.one(
            "SELECT actor AS by, at, until, cap_s, why FROM bumps WHERE job_id = ?", job["id"]
        )
        described = tx.one("SELECT text FROM descriptions WHERE job_id = ?", job["id"])
        private = job["privacy"] == Privacy.COUNTERS_ONLY
        return {
            "id": job["id"],
            "owner": job["owner"],
            "type": job["type"],
            "state": state,
            "wait_reason": job["wait_reason"],
            "class": job["class"],
            "priority": job["priority"],
            "sharing": "exclusive" if job["exclusive"] else "shareable",
            "sealed": bool(job["sealed"]),
            "privacy": job["privacy"],
            "ref": None if private else job["ref"],
            "description": None if private or described is None else described["text"],
            "bump": bump,
            "items": {"total": job["items_total"], **counts},
            "pin": {k: spec[k] for k in ("profile", "profile_sha", "image", "args")}
            | {"image_id": job["image_id"]},
            "request": spec["request"],
            "windows": spec["windows"],
            "grace_s": spec["grace_s"],
            "heartbeat_ttl_s": spec["heartbeat_ttl_s"],
            "slots": None if lease is None else lease["slots"],
            "yield_reason": None if lease is None else lease["yield_reason"],
            "created_at": job["created_at"],
            "finished_at": job["finished_at"],
        }

    def job(self, job_id: str) -> dict[str, Any]:
        with self._op() as (tx, box):
            return self._board_view(tx, self._job(tx, job_id), self._board(tx, box))

    def queue(self) -> dict[str, Any]:
        with self._op() as (tx, box):
            board = self._board(tx, box)
            rows = tx.all(
                "SELECT * FROM jobs WHERE finished_at IS NULL OR finished_at >= ?"
                " ORDER BY created_at",
                box.now - RECENT_S,
            )
            jobs = [self._board_view(tx, row, board) for row in rows]
            capacity = self._capacity(tx, box)
            return {
                "now": box.now,
                "mode": self._mode(tx).value,
                "effective_mode": board.effective_mode.value,
                "slots": box.slots,
                "reserved_interactive_slots": capacity.reserved if box.slots else None,
                "pinned": box.pinned,
                "request_lane": None if box.ack is None else box.ack.model_dump(),
                "jobs": jobs,
            }

    def _effective_mode(self, tx: Tx, box: Box) -> Mode:
        one_at_a_time = self._capacity(tx, box).serial or any(
            lease["exclusive"] and lease["slots"] == 1 for lease in self._live(tx)
        )
        return Mode.SERIAL if one_at_a_time else Mode.PARALLEL

    def _ordered(self, tx: Tx, box: Box) -> list[Row]:
        """Unfinished jobs, running ones first, then in the order the waiting ones
        would be served. Aging is not modelled here."""
        rows = tx.all(
            "SELECT j.*, b.at AS bumped_at FROM jobs j LEFT JOIN bumps b ON b.job_id = j.id"
            " WHERE j.finished_at IS NULL ORDER BY j.priority, j.waiting_since, j.id"
        )
        return sorted(
            rows,
            key=lambda r: (
                r["state"] != "running",
                policy.queue_key(r["priority"], r["bumped_at"], box.config),
            ),
        )

    def _board(self, tx: Tx, box: Box) -> BoardFacts:
        ordered = self._ordered(tx, box)
        waiting = [r["id"] for r in ordered if r["state"] != "running"]
        return BoardFacts(
            now=box.now,
            effective_mode=self._effective_mode(tx, box),
            predicted=self._predict(tx, box, ordered),
            positions={job_id: n for n, job_id in enumerate(waiting, start=1)},
        )

    def _board_view(self, tx: Tx, job: Row, board: BoardFacts) -> dict[str, Any]:
        """The job view plus what only holds at this moment: its place, rate and ETA."""
        view = self._job_view(tx, job)
        predicted = board.predicted.get(job["id"])
        rate = self._job_rate(tx, job["id"])
        eta: float | None = None
        basis: str | None = None
        total = job["items_total"]
        if job["state"] not in ENDED:
            per_h = None if rate is None else rate["items_per_h"]
            # Its own pace says nothing about a job that is not claiming items.
            if view["state"] == "running" and total is not None and per_h:
                left = max(0, total - view["items"]["ok"] - view["items"]["failed"])
                eta, basis = board.now + left * 3600 / per_h, "own-rate"
            elif predicted and predicted.get(board.effective_mode.value) is not None:
                eta, basis = predicted[board.effective_mode.value], "queue-model"
        return view | {
            "predicted_finish": predicted,
            "position": board.positions.get(job["id"]),
            "rate": rate,
            "eta": eta,
            "eta_basis": basis,
        }

    def _job_rate(self, tx: Tx, job_id: str) -> dict[str, Any] | None:
        """Throughput over the job's latest commits, against the time it was busy:
        overlapping items count once, gaps (preempted, asleep) not at all."""
        rows = tx.all(
            "SELECT claimed_at, committed_at, tokens_out FROM items"
            " WHERE job_id = ? AND state != 'claimed' ORDER BY committed_at DESC LIMIT ?",
            job_id,
            RATE_ITEMS,
        )
        if not rows:
            return None
        busy = _busy_s(rows)
        counted = [r for r in rows if r["tokens_out"] is not None]
        token_busy = _busy_s(counted)
        tokens = sum(r["tokens_out"] for r in counted)
        return {
            "tok_s": round(tokens / token_busy, 2) if token_busy > 0 else None,
            "items_per_h": round(len(rows) * 3600 / busy, 2) if busy > 0 else None,
            "sample_items": len(rows),
        }

    def _rates(self, tx: Tx) -> dict[str, dict[str, Any]]:
        """Per job type, from the most recent committed items."""
        samples: dict[str, list[Row]] = defaultdict(list)
        for row in tx.all(
            "SELECT * FROM (SELECT j.type, i.state, i.duration_s, i.concurrency, i.tokens_in,"
            " i.tokens_out, ROW_NUMBER() OVER"
            " (PARTITION BY j.type ORDER BY i.committed_at DESC) AS recent"
            " FROM items i JOIN jobs j ON j.id = i.job_id WHERE i.state != 'claimed')"
            " WHERE recent <= ?",
            HISTORY_ITEMS,
        ):
            samples[row["type"]].append(row)
        out = {}
        for name, rows in samples.items():
            single = [r["duration_s"] * predict.speed(r["concurrency"]) for r in rows]
            mean = sum(single) / len(single)
            by_concurrency: dict[int, list[float]] = defaultdict(list)
            for r in rows:
                by_concurrency[r["concurrency"]].append(r["duration_s"])
            out[name] = {
                "items": len(rows),
                "failed": sum(r["state"] == "failed" for r in rows),
                # One item's time with the GPU to itself, normalised by the model.
                "single_stream_item_s": mean if mean > 0 else None,
                "single_stream_items_per_h": 3600 / mean if mean > 0 else None,
                "observed": {
                    str(k): {"items": len(v), "mean_item_s": sum(v) / len(v)}
                    for k, v in sorted(by_concurrency.items())
                },
                "mean_tokens_in": _mean([r["tokens_in"] for r in rows]),
                "mean_tokens_out": _mean([r["tokens_out"] for r in rows]),
            }
        return out

    def history(self) -> dict[str, Any]:
        with self._op() as (tx, _box):
            return {"types": self._rates(tx)}

    def _predict(self, tx: Tx, box: Box, rows: list[Row]) -> dict[str, dict[str, float | None]]:
        """Epoch seconds each unfinished job ends, under each mode. *rows* are in
        the order they would be served."""
        rates = self._rates(tx)
        queue = []
        for row in rows:
            per_item = rates.get(row["type"], {}).get("single_stream_item_s")
            work = None
            if per_item is not None and row["items_total"] is not None:
                counts = self._counts(tx, row["id"])
                left = max(0, row["items_total"] - counts["ok"] - counts["failed"])
                work = left * per_item
            queue.append(
                predict.SimJob(
                    job_id=row["id"],
                    priority=row["priority"],
                    work_s=work,
                    exclusive=bool(row["exclusive"]),
                    slots=json.loads(row["spec"])["request"]["in_flight"],
                )
            )
        capacity = self._capacity(tx, box)
        out: dict[str, dict[str, float | None]] = {job.job_id: {} for job in queue}
        for mode in Mode:
            for job_id, seconds in predict.finish_in(queue, capacity, mode).items():
                known = seconds is not None and box.slots is not None
                out[job_id][mode.value] = box.now + seconds if known else None  # type: ignore[operator]
        return out

    def events(self, after: int, limit: int = 200) -> list[Row]:
        """The ledger from *after*. Read only: a board following the stream asks
        every second, which must not probe the box or rewrite the hold."""
        with self.store.tx() as tx:
            return tx.all("SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", after, limit)


def _busy_s(rows: list[Row]) -> float:
    """Seconds covered by at least one of these items' claim-to-commit spans."""
    total, covered = 0.0, float("-inf")
    for start, end in sorted((r["claimed_at"], r["committed_at"]) for r in rows):
        total += max(0.0, end - max(start, covered))
        covered = max(covered, end)
    return total


def _running(lease: Row) -> policy.Running:
    return policy.Running(
        lease_id=lease["id"],
        priority=lease["priority"],
        exclusive=bool(lease["exclusive"]),
        sealed=bool(lease["sealed"]),
        slots=lease["slots"],
        granted_at=lease["granted_at"],
        bumped=lease["bumped_at"] is not None,
    )


def _width(lease: Row, *, serial: bool) -> int:
    """How many of an exclusive lease's requests the proxy admits at once. Serial
    mode narrows it to one, except a sealed job's: serial mode never touches that,
    and its timing is measured at the concurrency it was granted."""
    return 1 if serial and not lease["sealed"] else int(lease["slots"])


def _windows(spec: dict[str, Any]) -> list[Window]:
    return [Window.model_validate(w) for w in spec["windows"]]


def _mean(values: list[int | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def _tighten_class(job_type: JobType, asked: str | None, config: DispatchConfig) -> tuple[str, int]:
    """A submission may ask for less urgency than its type, never more."""
    if job_type.job_class not in config.classes:
        raise JobLaneError(422, "job-type-names-unknown-class")
    cls = asked or job_type.job_class
    if cls not in config.classes:
        raise JobLaneError(422, "unknown-class")
    if config.classes[cls] < config.classes[job_type.job_class]:
        raise JobLaneError(422, "cannot-raise-priority")
    return cls, config.classes[cls]


def _stricter(base: Privacy, asked: Privacy | None) -> Privacy:
    if Privacy.COUNTERS_ONLY in (base, asked):
        return Privacy.COUNTERS_ONLY
    return Privacy.STANDARD
