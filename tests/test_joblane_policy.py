# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The job lane's pure parts: order, slot bounds, preemption, windows and the
predicted finish (requirements §4.9)."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from gpudrome.dispatch.config import DispatchConfig
from gpudrome.joblane import policy, predict
from gpudrome.joblane.policy import Capacity, Running, Waiting
from gpudrome.joblane.predict import SimJob
from gpudrome.joblane.spec import Mode, Window

CONFIG = DispatchConfig()
FOUR = Capacity(slots=4, reserved=1, interactive_max_priority=1)
PRIORITY = {"transcription": 0, "interactive": 1, "scheduled": 2, "adhoc": 3, "bulk": 4}


def waiting(
    job: str, cls: str = "bulk", since: float = 0.0, *, exclusive: bool = False, in_flight: int = 1
) -> Waiting:
    return Waiting(job, cls, PRIORITY[cls], exclusive, since, in_flight)


def running(  # noqa: PLR0913 — a test builder with defaults
    lease: str,
    priority: int = 4,
    *,
    exclusive: bool = False,
    sealed: bool = False,
    slots: int = 1,
    at: float = 0.0,
) -> Running:
    return Running(lease, priority, exclusive, sealed, slots, at)


def ids(jobs: list[Waiting]) -> list[str]:
    return [j.job_id for j in jobs]


# -- order ---------------------------------------------------------------------


def test_rank_is_priority_then_waiting_time() -> None:
    jobs = [
        waiting("bulk-new", since=50),
        waiting("bulk-old", since=10),
        waiting("chat", "interactive", since=90),
        waiting("sched", "scheduled", since=95),
    ]
    assert ids(policy.rank(jobs, CONFIG, 100)) == ["chat", "sched", "bulk-old", "bulk-new"]


def test_rank_ages_a_long_wait_but_never_into_the_interactive_tier() -> None:
    jobs = [
        waiting("old-bulk", since=0),
        waiting("fresh-adhoc", "adhoc", since=499),
        waiting("chat", "interactive", since=499),
    ]
    assert ids(policy.rank(jobs, CONFIG, 500)) == ["chat", "old-bulk", "fresh-adhoc"]


def test_rank_of_nothing_is_nothing() -> None:
    assert policy.rank([], CONFIG, 0) == []


# -- slots ----------------------------------------------------------------------


def test_leases_fill_the_free_slots_and_keep_one_for_interactive() -> None:
    jobs = [waiting(f"b{i}") for i in range(5)]
    grants, reasons = policy.plan_grants(jobs, [], FOUR)
    assert grants == {"b0": 1, "b1": 1, "b2": 1}
    assert reasons["b3"] == "no-free-slot"
    held = [running(f"l{i}") for i in range(3)]
    assert policy.plan_grants([waiting("chat", "interactive")], held, FOUR)[0] == {"chat": 1}


def test_a_single_slot_engine_reserves_nothing() -> None:
    one = Capacity(slots=1, reserved=0, interactive_max_priority=1)
    assert policy.plan_grants([waiting("b")], [], one)[0] == {"b": 1}


def test_in_flight_is_capped_by_the_free_slots() -> None:
    grants, _ = policy.plan_grants([waiting("wide", in_flight=48)], [running("l1")], FOUR)
    assert grants == {"wide": 2}


def test_an_exclusive_job_never_starts_beside_another() -> None:
    grants, reasons = policy.plan_grants([waiting("league", exclusive=True)], [running("l1")], FOUR)
    assert grants == {}
    assert reasons == {"league": "exclusive-pending"}


def test_nothing_starts_beside_a_running_exclusive_job() -> None:
    jobs = [waiting("chat", "interactive"), waiting("bulk")]
    grants, reasons = policy.plan_grants(jobs, [running("l1", exclusive=True)], FOUR)
    assert grants == {}
    assert set(reasons.values()) == {"exclusive-running"}


def test_a_waiting_exclusive_job_is_not_overtaken_forever() -> None:
    jobs = [waiting("league", exclusive=True), waiting("later", since=1)]
    grants, reasons = policy.plan_grants(jobs, [running("l1")], FOUR)
    assert grants == {}
    assert reasons["later"] == "exclusive-pending"


def test_an_exclusive_job_gets_its_in_flight_of_the_non_reserved_slots() -> None:
    """Planted: exclusive means no other *jobs*, not one request."""
    grants, _ = policy.plan_grants([waiting("league", exclusive=True, in_flight=4)], [], FOUR)
    assert grants == {"league": 3}
    narrow = policy.plan_grants([waiting("two", exclusive=True, in_flight=2)], [], FOUR)
    assert narrow[0] == {"two": 2}


@pytest.mark.parametrize("cls", ["transcription", "interactive"])
def test_an_exclusive_job_never_gets_the_reserved_slot(cls: str) -> None:
    urgent = waiting("urgent", cls, exclusive=True, in_flight=4)
    assert policy.plan_grants([urgent], [], FOUR)[0] == {"urgent": 3}


def test_another_job_still_waits_beside_a_wide_exclusive_one() -> None:
    """Planted: a free slot is left, and nobody else gets it."""
    jobs = [waiting("league", exclusive=True, in_flight=2), waiting("other", since=1)]
    grants, reasons = policy.plan_grants(jobs, [], FOUR)
    assert list(grants) == ["league"]
    assert reasons["other"] == "exclusive-pending"
    held = [running("league", exclusive=True, slots=2)]
    later = [waiting("chat", "interactive"), waiting("bulk")]
    grants, reasons = policy.plan_grants(later, held, FOUR)
    assert grants == {}
    assert reasons == {"chat": "exclusive-running", "bulk": "exclusive-running"}


@pytest.mark.parametrize("exclusive", [False, True])
def test_serial_mode_grants_one_slot_to_one_job(exclusive: bool) -> None:
    """Planted: serial mode stays one slot, exclusive or not."""
    serial = Capacity(slots=4, reserved=1, interactive_max_priority=1, serial=True)
    jobs = [waiting("a", exclusive=exclusive, in_flight=4), waiting("b", since=1)]
    grants, reasons = policy.plan_grants(jobs, [], serial)
    assert grants == {"a": 1}
    assert reasons["b"] == ("exclusive-pending" if exclusive else "serial-mode")


# -- preemption -------------------------------------------------------------------


def test_preemption_follows_the_priority_table() -> None:
    allowed = {
        (w, r) for w in range(5) for r in range(5) if policy.preempts(w, running("l", priority=r))
    }
    assert allowed == {(0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (2, 4), (3, 4)}


def test_a_sealed_job_is_never_preempted() -> None:
    sealed = running("l", priority=4, sealed=True)
    assert not any(policy.preempts(p, sealed) for p in range(5))
    assert policy.preemptions([waiting("t", "transcription", exclusive=True)], [sealed], FOUR) == {}


def test_only_as_many_leases_yield_as_the_waiting_job_needs() -> None:
    held = [running("old", priority=3, at=1), running("mid", at=2), running("new", at=3)]
    full = Capacity(slots=3, reserved=0, interactive_max_priority=1)
    asked = policy.preemptions([waiting("sched", "scheduled")], held, full)
    assert asked == {"new": "preempted"}


def test_no_one_yields_when_there_is_room() -> None:
    assert policy.preemptions([waiting("chat", "interactive")], [running("l1")], FOUR) == {}


def test_no_one_yields_when_yielding_would_not_be_enough() -> None:
    held = [running("sealed", sealed=True), running("bulk")]
    assert policy.preemptions([waiting("x", "scheduled", exclusive=True)], held, FOUR) == {}


def test_an_exclusive_preemptor_clears_every_lease() -> None:
    held = [running("a"), running("b", priority=3)]
    asked = policy.preemptions([waiting("t", "transcription", exclusive=True)], held, FOUR)
    assert set(asked) == {"a", "b"}


def test_the_same_priority_never_preempts() -> None:
    full = Capacity(slots=1, reserved=0, interactive_max_priority=1)
    assert policy.preemptions([waiting("b2")], [running("b1")], full) == {}


def test_serial_excess_keeps_the_sealed_or_most_urgent_lease() -> None:
    held = [running("urgent", priority=2), running("sealed", sealed=True), running("bulk")]
    assert set(policy.serial_excess(held)) == {"urgent", "bulk"}
    assert policy.serial_excess([running("a", priority=4), running("b", priority=2)]) == ["a"]
    assert policy.serial_excess([running("only")]) == []


# -- windows ------------------------------------------------------------------------


def at(day: int, clock: str) -> float:
    """2026-11-30 is a Monday."""
    hour, minute = map(int, clock.split(":"))
    zone = ZoneInfo("Europe/Prague")
    return datetime(2026, 11, 30, hour, minute, tzinfo=zone).timestamp() + day * 86400


@pytest.mark.parametrize(
    ("day", "clock", "open_"),
    [
        (0, "21:59", False),
        (0, "22:00", True),
        (1, "05:59", True),  # Monday's window runs into Tuesday
        (1, "06:00", False),
        (1, "23:00", False),  # no window opens on Tuesday
        (0, "05:00", False),  # nor did one open on Sunday
    ],
)
def test_a_night_window_belongs_to_the_day_it_opens(day: int, clock: str, open_: bool) -> None:
    night = Window(days=[0], start="22:00", end="06:00")
    assert policy.window_open([night], at(day, clock)) is open_


def test_day_window_and_no_window() -> None:
    day = Window(days=[0], start="05:30", end="07:00")
    assert policy.window_open([day], at(0, "05:30"))
    assert not policy.window_open([day], at(0, "07:00"))
    assert policy.window_open([], at(0, "12:00"))


# -- predicted finish ----------------------------------------------------------------

HOUR = 3600.0
NIGHT = [("smoke", 0.3), ("extract", 1.5), ("rollouts", 4.0), ("league", 7.5)]


def test_prediction_reproduces_the_measured_queue_model() -> None:
    """The measured scenario: 13.3 h serial, 8.8 h parallel."""
    four = Capacity(slots=4, reserved=0, interactive_max_priority=1)
    jobs = [SimJob(name, 4, hours * HOUR) for name, hours in NIGHT]
    serial = predict.finish_in(jobs, four, Mode.SERIAL)
    parallel = predict.finish_in(jobs, four, Mode.PARALLEL)
    assert max(v for v in serial.values() if v) / HOUR == pytest.approx(13.3, abs=0.05)
    assert max(v for v in parallel.values() if v) / HOUR == pytest.approx(8.8, abs=0.05)


def test_prediction_honours_the_reserved_slot_and_exclusive_jobs() -> None:
    jobs = [SimJob("league", 4, HOUR, exclusive=True), SimJob("bulk", 4, HOUR)]
    done = predict.finish_in(jobs, FOUR, Mode.PARALLEL)
    assert done == {"league": pytest.approx(HOUR), "bulk": pytest.approx(2 * HOUR)}
    three = predict.finish_in([SimJob(n, 4, HOUR) for n in "abcd"], FOUR, Mode.PARALLEL)
    assert three["d"] is not None
    assert three["a"] is not None
    assert three["d"] > three["a"]


def test_a_wide_exclusive_job_is_predicted_at_its_width() -> None:
    league = [SimJob("league", 4, HOUR, exclusive=True, slots=4)]
    done = predict.finish_in(league, FOUR, Mode.PARALLEL)
    assert done == {"league": pytest.approx(HOUR / (3 * predict.speed(3)))}
    assert predict.finish_in(league, FOUR, Mode.SERIAL) == {"league": pytest.approx(HOUR)}


def test_an_unmeasured_job_is_never_given_a_number() -> None:
    jobs = [SimJob("known", 1, HOUR), SimJob("unknown", 4, None), SimJob("after", 4, HOUR)]
    done = predict.finish_in(jobs, FOUR, Mode.SERIAL)
    assert done == {"known": pytest.approx(HOUR), "unknown": None, "after": None}


def test_speed_beyond_the_measured_slots_holds_total_throughput() -> None:
    assert 8 * predict.speed(8) == pytest.approx(4 * predict.speed(4))
