# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The hold through which an exclusive job keeps the request lane out, over real
sockets: the real proxy under uvicorn, a stub engine, and the hold file written
as the job lane writes it. The rule under test is as much what it must NOT do:
block serving when the manager is gone."""

import hashlib
import json
import time

import httpx
import pytest

from gpudrome.dispatch import hold as holds
from gpudrome.dispatch.config import DispatchConfig
from gpudrome.dispatch.scheduler import Scheduler
from gpudrome.settings import Settings
from tests.conftest import auth
from tests.test_joblane_support import PROJECT_A, Harness, harness
from tests.test_proxy_http import Lane, lane, until

__all__ = ["harness", "lane"]

SECRET = "synthetic-lease-secret"  # noqa: S105
HOLDER = {"x-job-lease": SECRET}


def hold(
    st: Settings,
    *,
    expires_in: float | None = 60,
    holder: str | None = SECRET,
    ident: str = "l-1",
    slots: int = 1,
) -> None:
    # Written as raw JSON: the file is the contract between the two processes.
    body = {
        "id": ident,
        "serial": slots == 1,
        "holder_sha256": None if holder is None else hashlib.sha256(holder.encode()).hexdigest(),
        "expires_at": None if expires_in is None else time.time() + expires_in,
    }
    if slots > 1:
        body["slots"] = slots
    st.dispatch_hold_file.write_text(json.dumps(body))


def ack(st: Settings) -> holds.Ack | None:
    return holds.read_ack(st.dispatch_ack_file, time.time())


def waiting(lane: Lane, cls: str) -> int:
    return int(lane.row(cls)["waiting"])


def test_a_live_hold_admits_only_its_leases_requests(lane: Lane) -> None:
    lane.engine.slots = 4
    hold(lane.settings)
    other = lane.start("other")
    wrong = lane.start("wrong", headers={"x-job-lease": "synthetic-wrong-secret"})
    until(lambda: waiting(lane, "bulk") == 2)
    mine = lane.start("mine", headers=HOLDER)
    assert mine.result(timeout=10).status_code == 200
    time.sleep(1.2)  # several ticks
    assert lane.engine.arrived == ["mine"]
    assert lane.metrics()["hold"] == "l-1"
    holds.write_hold(lane.settings.dispatch_hold_file, None)
    assert other.result(timeout=10).status_code == 200
    assert wrong.result(timeout=10).status_code == 200


def test_an_expired_hold_is_ignored(lane: Lane) -> None:
    hold(lane.settings, expires_in=-1)
    assert lane.start("other").result(timeout=10).status_code == 200


def test_a_dead_managers_hold_lapses_and_waiting_requests_go(lane: Lane) -> None:
    """The file is left behind and nothing ever rewrites it."""
    hold(lane.settings, expires_in=2)
    started = time.monotonic()
    other = lane.start("other")
    until(lambda: waiting(lane, "bulk") == 1)
    assert not other.done()
    assert other.result(timeout=10).status_code == 200
    assert time.monotonic() - started >= 1.5


@pytest.mark.parametrize(
    "garbage",
    [
        b"",
        b"{",
        b"[1]",
        b'{"id": "x", "serial": true, "holder_sha256": "abc"}',  # excludes forever
        b'{"id": "x", "surprise": 1}',
        b"\xff\xfe",
    ],
)
def test_an_unreadable_hold_blocks_nothing(lane: Lane, garbage: bytes) -> None:
    lane.settings.dispatch_hold_file.write_bytes(garbage)
    assert lane.start("other").result(timeout=10).status_code == 200


def test_an_admitted_request_is_untouched_and_the_holder_waits_for_it(lane: Lane) -> None:
    lane.engine.slots = 4
    early = lane.start("early", hold=True)
    until(lambda: lane.engine.arrived == ["early"])
    hold(lane.settings)
    mine = lane.start("mine", headers=HOLDER)
    until(lambda: (a := ack(lane.settings)) is not None and a.others_active == 1)
    time.sleep(1.2)
    assert lane.engine.arrived == ["early"]
    assert lane.engine.hung_up == []
    lane.engine.release("early")
    assert early.result(timeout=10).status_code == 200
    assert mine.result(timeout=10).status_code == 200
    until(lambda: (a := ack(lane.settings)) is not None and a.others_active == 0)


def test_the_holder_runs_one_request_at_a_time(lane: Lane) -> None:
    lane.engine.slots = 4
    hold(lane.settings)
    first = lane.start("first", hold=True, headers=HOLDER)
    until(lambda: lane.engine.arrived == ["first"])
    second = lane.start("second", headers=HOLDER)
    time.sleep(1.2)
    assert lane.engine.arrived == ["first"]
    lane.engine.release("first")
    assert first.result(timeout=10).status_code == 200
    assert second.result(timeout=10).status_code == 200


def test_the_holder_gets_exactly_its_slots_and_the_next_request_waits(lane: Lane) -> None:
    """Planted. The engine has a free slot throughout: the hold is the cap."""
    lane.engine.slots = 4
    lane.configure(reserved_interactive_slots=0)
    hold(lane.settings, slots=3)
    mine = [lane.start(f"mine-{i}", hold=True, headers=HOLDER) for i in range(3)]
    until(lambda: len(lane.engine.arrived) == 3)
    fourth = lane.start("mine-3", headers=HOLDER)
    other = lane.start("other", "interactive")
    until(lambda: waiting(lane, "bulk") == 1 and waiting(lane, "interactive") == 1)
    time.sleep(1.2)
    assert sorted(lane.engine.arrived) == ["mine-0", "mine-1", "mine-2"]
    lane.engine.release("mine-0")
    assert fourth.result(timeout=10).status_code == 200
    assert not other.done()
    holds.write_hold(lane.settings.dispatch_hold_file, None)
    lane.engine.release_all()
    assert all(f.result(timeout=10).status_code == 200 for f in [*mine, other])


def test_a_wide_holder_still_waits_for_an_earlier_request(lane: Lane) -> None:
    """With room under its cap, the holder must still not run beside anyone."""
    lane.engine.slots = 4
    early = lane.start("early", hold=True)
    until(lambda: lane.engine.arrived == ["early"])
    hold(lane.settings, slots=3)
    mine = lane.start("mine", headers=HOLDER)
    until(lambda: (a := ack(lane.settings)) is not None and a.others_active == 1)
    time.sleep(1.2)
    assert lane.engine.arrived == ["early"]
    lane.engine.release("early")
    assert early.result(timeout=10).status_code == 200
    assert mine.result(timeout=10).status_code == 200


def test_serial_mode_is_one_at_a_time_for_everyone(lane: Lane) -> None:
    lane.engine.slots = 4
    hold(lane.settings, holder=None, expires_in=None, ident="serial-mode")
    first = lane.start("first", hold=True)
    until(lambda: lane.engine.arrived == ["first"])
    second = lane.start("second")
    until(lambda: waiting(lane, "bulk") == 1)
    time.sleep(1.2)
    assert lane.engine.arrived == ["first"]
    lane.engine.release("first")
    assert first.result(timeout=10).status_code == 200
    assert second.result(timeout=10).status_code == 200


def test_a_hold_lifted_frees_the_waiting_requests_without_new_traffic(lane: Lane) -> None:
    hold(lane.settings)
    other = lane.start("other")
    until(lambda: waiting_in_ack(lane.settings) is not None)
    lane.settings.dispatch_hold_file.unlink()
    assert other.result(timeout=10).status_code == 200
    until(lambda: (a := ack(lane.settings)) is not None and a.hold_id is None)


def waiting_in_ack(st: Settings) -> int | None:
    said = ack(st)
    return None if said is None else said.waiting_min_priority


def test_the_ack_reports_the_most_urgent_waiting_request(lane: Lane) -> None:
    hold(lane.settings)
    batch = lane.start("batch")
    until(lambda: waiting_in_ack(lane.settings) == 4)
    chat = lane.start("chat", "interactive")
    until(lambda: waiting_in_ack(lane.settings) == 1)
    assert ack(lane.settings).hold_id == "l-1"  # type: ignore[union-attr]
    holds.write_hold(lane.settings.dispatch_hold_file, None)
    assert batch.result(timeout=10).status_code == 200
    assert chat.result(timeout=10).status_code == 200


def test_requests_held_back_cannot_fill_the_queue_against_the_holder(lane: Lane) -> None:
    lane.configure(max_waiting_per_class=1)
    hold(lane.settings)
    blocked = lane.start("blocked")
    until(lambda: waiting(lane, "bulk") == 1)
    assert lane.start("overflow").result(timeout=10).status_code == 429
    assert lane.start("mine", headers=HOLDER).result(timeout=10).status_code == 200
    holds.write_hold(lane.settings.dispatch_hold_file, None)
    assert blocked.result(timeout=10).status_code == 200


def test_the_lease_secret_never_reaches_the_engine(lane: Lane) -> None:
    hold(lane.settings)
    assert lane.start("mine", headers=HOLDER).result(timeout=10).status_code == 200
    sent = lane.engine.requests["mine"]["headers"]
    assert b"x-job-lease" not in {k.lower() for k, _ in sent}


def test_health_checks_pass_a_hold(lane: Lane) -> None:
    hold(lane.settings)
    got = httpx.get(f"{lane.url}/health", trust_env=False, timeout=10)
    assert got.status_code == 200


def test_a_gated_head_does_not_hide_the_holder_behind_it() -> None:
    scheduler = Scheduler(DispatchConfig, lambda: 0.0, gate=lambda t: t.lease == "mine")
    other = scheduler.submit("bulk", 4)
    mine = scheduler.submit("bulk", 4, lease="mine")
    assert mine.admitted_at is not None
    assert other.admitted_at is None
    assert scheduler.waiting() == [other]


def test_a_limit_never_removes_an_admitted_request() -> None:
    limit: list[int | None] = [None]
    scheduler = Scheduler(DispatchConfig, lambda: 0.0, limit=lambda: limit[0])
    scheduler.set_capacity(4)
    held = [scheduler.submit("bulk", 4) for _ in range(3)]
    limit[0] = 1
    queued = scheduler.submit("interactive", 1)
    scheduler.refresh()
    assert set(scheduler.admitted()) == set(held)
    for ticket in held:
        assert queued.admitted_at is None
        scheduler.finish(ticket)
    assert queued.admitted_at is not None


# -- both halves together ---------------------------------------------------------


def test_the_job_lane_and_the_proxy_agree_on_an_exclusive_job(lane: Lane, harness: Harness) -> None:
    harness.restart_manager()
    manager = harness.client.app.state.joblane  # type: ignore[attr-defined]
    manager.clock = time.time
    # Submission checks the pinned profile's port against the upstream (8081 by
    # default); the proxy is then pointed at the stub.
    lane.config_file.unlink()
    league = harness.worker("league")
    lane.configure()
    assert league.ask()["status"] == "draining"
    until(lambda: league.beat()["state"] == "active")
    other = lane.start("other")
    until(lambda: waiting(lane, "bulk") == 1)
    mine = lane.start("mine", headers={"x-job-lease": league.secret, **auth(PROJECT_A)})
    assert mine.result(timeout=10).status_code == 200
    assert lane.engine.arrived == ["mine"]
    assert league.done().status_code == 200
    assert other.result(timeout=10).status_code == 200


def test_a_wide_exclusive_lease_runs_its_slots_through_the_proxy(
    lane: Lane, harness: Harness
) -> None:
    harness.restart_manager()
    manager = harness.client.app.state.joblane  # type: ignore[attr-defined]
    manager.clock = time.time
    lane.config_file.unlink()
    matchplay = harness.worker("matchplay")
    lane.engine.slots = 4
    lane.configure()
    assert matchplay.ask()["slots"] == 3
    until(lambda: matchplay.beat()["state"] == "active")
    headers = {"x-job-lease": matchplay.secret, **auth(PROJECT_A)}
    mine = [lane.start(f"mine-{i}", hold=True, headers=headers) for i in range(4)]
    until(lambda: len(lane.engine.arrived) == 3 and waiting(lane, "bulk") == 1)
    time.sleep(1.2)
    assert len(lane.engine.arrived) == 3
    lane.engine.release_all()
    assert all(f.result(timeout=10).status_code == 200 for f in mine)
    assert matchplay.done().status_code == 200
