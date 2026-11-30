# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Bump (§4.9): front of the queue, preemption between items, what it never
touches, how it ends, who may do it and what the ledgers keep."""

import json
import sqlite3
from contextlib import closing
from typing import Any

import pytest
from httpx import Response

from gpudrome.joblane.store import Store
from tests.conftest import ADMIN_TOKEN, OPERATE_TOKEN, READ_TOKEN, auth
from tests.test_joblane_support import (
    JOB_TYPES,
    PROJECT_A,
    Harness,
    Worker,
    harness,
    pin_box,
    set_mode,
)

__all__ = ["harness"]

H12 = 12 * 3600


def bump(h: Harness, job_id: str, token: str = ADMIN_TOKEN, **body: Any) -> Response:
    url = f"/api/gpu/jobs/{job_id}/bump"
    response: Response = h.client.post(url, json=body or None, headers=auth(token))
    return response


def bumped(h: Harness, job_id: str, **body: Any) -> dict[str, Any]:
    response = bump(h, job_id, **body)
    assert response.status_code == 200, response.text
    return dict(response.json())


def unbump(h: Harness, job_id: str, token: str = ADMIN_TOKEN) -> Response:
    response: Response = h.client.delete(f"/api/gpu/jobs/{job_id}/bump", headers=auth(token))
    return response


def positions(h: Harness) -> list[str]:
    got = h.client.get("/api/gpu/queue", headers=auth(READ_TOKEN)).json()
    waiting = [j for j in got["jobs"] if j["position"] is not None]
    return [j["id"] for j in sorted(waiting, key=lambda j: j["position"])]


def full_house(h: Harness, *types: str) -> list[Worker]:
    """The three non-reserved slots, filled in this order."""
    workers = []
    for type_ in types:
        workers.append(h.worker(type_).granted())
        h.advance(1)
    return workers


def yields(workers: list[Worker]) -> list[str | None]:
    return [w.beat()["reason"] for w in workers]


# -- front of the queue --------------------------------------------------------


def test_a_bumped_job_goes_to_the_front_of_the_queue(harness: Harness) -> None:
    older = harness.submit("checks")
    harness.advance(5)
    newer = harness.submit("extract")
    assert positions(harness) == [older, newer]
    bumped(harness, newer)
    assert positions(harness) == [newer, older]


def test_interactive_jobs_still_come_before_a_bumped_one(harness: Harness) -> None:
    bulk = harness.submit("extract")
    chat = harness.submit("smoke")
    bumped(harness, bulk)
    assert positions(harness) == [chat, bulk]


def test_the_latest_bump_is_in_front(harness: Harness) -> None:
    first = harness.submit("extract")
    second = harness.submit("extract")
    bumped(harness, second)
    harness.advance(1)
    bumped(harness, first)
    assert positions(harness) == [first, second]
    harness.advance(1)
    bumped(harness, second)  # again: back to the front
    assert positions(harness) == [second, first]


def test_a_bumped_job_gets_the_next_free_slot(harness: Harness) -> None:
    running = [harness.worker("extract", sealed=True).granted() for _ in range(3)]
    checks = harness.worker("checks")
    harness.advance(5)
    late = harness.worker("extract")
    bumped(harness, late.job_id)
    assert checks.ask()["status"] == "wait"
    assert late.ask()["status"] == "wait"
    running[0].release()
    assert checks.ask()["status"] == "wait"
    assert late.ask()["status"] == "granted"


# -- preemption ----------------------------------------------------------------


@pytest.mark.parametrize("victim", ["extract", "spike", "checks"])
def test_a_bumped_job_preempts_everything_below_interactive(harness: Harness, victim: str) -> None:
    running = [harness.worker("extract", sealed=True).granted() for _ in range(2)]
    harness.advance(1)
    running += full_house(harness, victim)
    wanted = harness.worker("extract")
    assert wanted.ask()["status"] == "wait"
    assert yields(running) == [None, None, None]
    bumped(harness, wanted.job_id)
    assert wanted.ask()["status"] == "wait"  # not before the item boundary
    assert yields(running) == [None, None, "preempted-by-bump"]
    assert running[2].release().status_code == 200
    assert wanted.ask()["status"] == "granted"


def test_preemption_waits_for_the_item_boundary(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract", "extract")
    victim = running[2]
    assert victim.claim("item-1").json()["status"] == "claimed"
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    wanted.ask()
    assert victim.commit("item-1").json()["status"] == "committed"
    assert victim.claim("item-2").json() == {"status": "yield", "reason": "preempted-by-bump"}


def test_a_bumped_job_nobody_asks_for_preempts_no_one(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract", "extract")
    bumped(harness, harness.submit("extract"))
    assert yields(running) == [None, None, None]


@pytest.mark.parametrize("type_", ["extract", "spike", "checks"])
def test_a_bump_never_preempts_a_sealed_job(harness: Harness, type_: str) -> None:
    running = [harness.worker(type_, sealed=True).granted() for _ in range(3)]
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    assert wanted.ask()["status"] == "wait"
    assert yields(running) == [None, None, None]


def test_a_bump_never_preempts_interactive_work(harness: Harness) -> None:
    running = [harness.worker("smoke").granted() for _ in range(4)]
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    assert wanted.ask()["status"] == "wait"
    assert yields(running) == [None, None, None, None]


def test_a_bump_never_preempts_a_transcription(harness: Harness) -> None:
    types = {**JOB_TYPES["types"], "transcribe": {"profile": "beta", "class": "transcription"}}
    harness.settings.job_types_file.write_text(json.dumps({"types": types}))
    running = [harness.worker("transcribe").granted() for _ in range(4)]
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    assert wanted.ask()["status"] == "wait"
    assert yields(running) == [None, None, None, None]


def test_a_sealed_lease_is_passed_over_for_one_that_may_be_asked(harness: Harness) -> None:
    """The sealed job is the newest and least urgent: first in line if it counted."""
    running = full_house(harness, "checks", "checks")
    running.append(harness.worker("extract", sealed=True).granted())
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    wanted.ask()
    assert yields(running) == [None, "preempted-by-bump", None]


def league(h: Harness, **body: Any) -> Worker:
    """An exclusive league holding the GPU, mid-match."""
    worker = h.worker("league", **body)
    assert worker.ask()["status"] == "draining"
    h.proxy_says()
    assert worker.beat()["state"] == "active"
    assert worker.claim("match-1").json()["status"] == "claimed"
    return worker


def test_a_bump_preempts_an_exclusive_league_at_the_match_boundary(harness: Harness) -> None:
    running = league(harness)
    wanted = harness.worker("extract")
    assert wanted.ask()["status"] == "wait"
    assert running.beat()["should_yield"] is False
    bumped(harness, wanted.job_id)
    assert wanted.ask()["status"] == "wait"
    assert running.beat()["reason"] == "preempted-by-bump"
    # The match in hand finishes and is kept; the next one is not started.
    assert running.commit("match-1").json()["status"] == "committed"
    assert running.claim("match-2").json()["status"] == "yield"
    running.release()
    assert wanted.ask()["status"] == "granted"
    assert running.ask()["status"] == "wait"


def test_a_bump_leaves_a_sealed_league_alone(harness: Harness) -> None:
    running = league(harness, sealed=True)
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    assert wanted.ask()["status"] == "wait"
    assert running.beat()["should_yield"] is False


def test_scheduled_work_cannot_preempt_a_bumped_job(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract", "extract")
    for worker in running:
        bumped(harness, worker.job_id)
    checks = harness.worker("checks")
    assert checks.ask()["status"] == "wait"
    assert yields(running) == [None, None, None]


def test_interactive_work_still_preempts_a_bumped_job(harness: Harness) -> None:
    running = [harness.worker("extract").granted() for _ in range(3)]
    for worker in running:
        bumped(harness, worker.job_id)
    harness.worker("smoke").granted()  # the reserved slot
    chat = harness.worker("smoke")
    assert chat.ask()["status"] == "wait"
    assert yields(running).count("preempted") == 1


def test_one_bumped_job_does_not_preempt_another(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract", "extract")
    for worker in running:
        bumped(harness, worker.job_id)
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    assert wanted.ask()["status"] == "wait"
    assert yields(running) == [None, None, None]


def test_bumping_a_running_job_withdraws_its_yield(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract", "extract")
    assert harness.worker("checks").ask()["status"] == "wait"
    victim = running[2]
    assert victim.beat()["should_yield"] is True
    bumped(harness, victim.job_id)
    assert victim.beat()["should_yield"] is False


def test_serial_mode_keeps_the_bumped_lease(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract")
    bumped(harness, running[1].job_id)
    set_mode(harness, "serial")
    assert yields(running) == ["serial-mode", None]


@pytest.mark.parametrize(("waiting", "yielding"), [(2, False), (1, True)])
def test_only_interactive_requests_stop_a_bumped_exclusive_job(
    harness: Harness, waiting: int, yielding: bool
) -> None:
    worker = harness.worker("league")
    assert worker.ask()["status"] == "draining"
    harness.proxy_says()
    assert worker.beat()["state"] == "active"
    bumped(harness, worker.job_id)
    harness.proxy_says(waiting=waiting)
    assert worker.beat()["should_yield"] is yielding


# -- how long it lasts ---------------------------------------------------------


def test_the_cap_defaults_to_twelve_hours(harness: Harness) -> None:
    job = bumped(harness, harness.submit("extract"))
    now = harness.clock.now
    assert job["bump"] == {
        "by": "root",
        "at": now,
        "until": now + H12,
        "cap_s": H12,
        "why": None,
    }


def test_the_box_cap_is_configurable_and_a_bump_may_only_shorten_it(harness: Harness) -> None:
    harness.settings.job_types_file.write_text(json.dumps({**JOB_TYPES, "bump_cap_s": 600}))
    job_id = harness.submit("extract")
    assert bumped(harness, job_id)["bump"]["cap_s"] == 600
    assert bumped(harness, job_id, cap_s=60)["bump"]["cap_s"] == 60
    refused = bump(harness, job_id, cap_s=601)
    assert refused.status_code == 422
    assert refused.json()["detail"]["code"] == "cap-too-long"
    assert bump(harness, job_id, cap_s=0).status_code == 422


def test_a_bump_expires_at_its_cap(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract", "extract")
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id, cap_s=20)
    wanted.ask()
    assert yields(running).count("preempted-by-bump") == 1
    harness.advance(19)
    assert harness.job(wanted.job_id)["bump"] is not None
    harness.advance(2)
    assert harness.job(wanted.job_id)["bump"] is None
    assert yields(running) == [None, None, None]
    assert ("bump-expired", None) in harness.events(wanted.job_id)


def test_a_bump_lasts_across_leases_until_the_job_completes(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=1)
    bumped(harness, worker.job_id)
    worker.granted()
    assert worker.release().status_code == 200
    assert harness.job(worker.job_id)["bump"] is not None
    worker.granted()
    worker.do("item-1")
    assert worker.done().status_code == 200
    assert harness.job(worker.job_id)["bump"] is None
    assert ("bump-expired", None) not in harness.events(worker.job_id)


def test_a_bump_survives_a_manager_restart(harness: Harness) -> None:
    job_id = harness.submit("extract")
    bumped(harness, job_id)
    harness.restart_manager()
    assert harness.job(job_id)["bump"]["by"] == "root"


def test_un_bump_restores_the_order_and_withdraws_the_preemption(harness: Harness) -> None:
    running = full_house(harness, "extract", "extract", "extract")
    wanted = harness.worker("extract")
    bumped(harness, wanted.job_id)
    wanted.ask()
    response = unbump(harness, wanted.job_id)
    assert response.status_code == 200
    assert response.json()["bump"] is None
    assert yields(running) == [None, None, None]
    # Repeating it is harmless and leaves no second ledger row.
    assert unbump(harness, wanted.job_id).status_code == 200
    assert [e for e, _ in harness.events(wanted.job_id)].count("unbump") == 1


# -- who, and what is refused --------------------------------------------------


@pytest.mark.parametrize("token", [READ_TOKEN, OPERATE_TOKEN, PROJECT_A])
def test_only_an_admin_bumps_and_un_bumps(harness: Harness, token: str) -> None:
    job_id = harness.submit("extract")
    assert bump(harness, job_id, token=token).status_code == 403
    bumped(harness, job_id)
    assert unbump(harness, job_id, token=token).status_code == 403
    assert harness.job(job_id)["bump"] is not None


def test_pinned_mode_refuses_bump_and_un_bump(harness: Harness) -> None:
    job_id = harness.submit("extract")
    pin_box(harness)
    assert bump(harness, job_id).status_code == 423
    assert unbump(harness, job_id).status_code == 423


def test_an_ended_or_cancelled_job_cannot_be_bumped(harness: Harness) -> None:
    ended = harness.worker("extract")
    ended.cancel()
    response = bump(harness, ended.job_id)
    assert (response.status_code, response.json()["detail"]["code"]) == (409, "job-ended")
    running = harness.worker("extract").granted()
    running.cancel()
    response = bump(harness, running.job_id)
    assert (response.status_code, response.json()["detail"]["code"]) == (409, "job-cancelling")
    assert bump(harness, "j-nothing").status_code == 404


def test_a_why_is_a_slug_and_never_on_a_counters_only_job(harness: Harness) -> None:
    job_id = harness.submit("extract")
    assert bumped(harness, job_id, why="release-gate")["bump"]["why"] == "release-gate"
    assert bump(harness, job_id, why="free text here").status_code == 422
    private = bump(harness, harness.submit("private"), why="release-gate")
    assert private.status_code == 422
    assert private.json()["detail"]["code"] == "why-refused-for-counters-only"


# -- the ledgers ---------------------------------------------------------------


def test_the_ledger_records_who_when_and_the_cap(harness: Harness) -> None:
    job_id = harness.submit("extract")
    bumped(harness, job_id, cap_s=300, why="gate")
    when = harness.clock.now
    harness.advance(5)
    unbump(harness, job_id)
    rows = harness.client.app.state.joblane.events(0, 1000)  # type: ignore[attr-defined]
    got = [
        (r["event"], r["actor"], r["ts"], r["cap_s"], r["reason"])
        for r in rows
        if r["event"] in ("bump", "unbump")
    ]
    assert got == [
        ("bump", "root", when, 300, "gate"),
        ("unbump", "root", when + 5, None, None),
    ]
    audit = harness.client.get("/api/audit", headers=auth(READ_TOKEN)).json()
    actions = [(a["actor"], a["action"], a["outcome"]) for a in audit]
    assert ("root", "gpu:bump", "ok") in actions
    assert ("root", "gpu:unbump", "ok") in actions


def test_a_ledger_from_before_the_bump_gains_its_columns(harness: Harness) -> None:
    """The live box has an events table without them, and it is append-only."""
    path = harness.settings.joblane_db
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,"
            " event TEXT NOT NULL, job_id TEXT, lease_id TEXT, reason TEXT)"
        )
        conn.execute("INSERT INTO events (ts, event) VALUES (1.0, 'mode')")
    with Store(path).tx() as tx:
        rows = tx.all("SELECT * FROM events")
    assert [(r["event"], r["actor"], r["cap_s"]) for r in rows] == [("mode", None, None)]
    harness.restart_manager()
    bumped(harness, harness.submit("extract"))
