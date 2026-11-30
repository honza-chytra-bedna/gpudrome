# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""``/api/gpu``: submission and pins, the lease life cycle, modes, windows,
cancel, pinned mode, the ledger, history and predicted finish, and who may do
what (requirements §4.4, §4.9)."""

import asyncio
import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from gpudrome.auth import Actor, Scope
from gpudrome.joblane import api
from tests.conftest import ADMIN_TOKEN, OPERATE_TOKEN, READ_TOKEN, auth
from tests.test_joblane_support import (
    JOB_TYPES,
    PROJECT_A,
    PROJECT_B,
    Harness,
    Worker,
    harness,
    pin_box,
    set_mode,
)

__all__ = ["harness"]


def refusal(h: Harness, body: dict[str, Any]) -> str:
    response = h.client.post("/api/gpu/jobs", json=body, headers=auth(PROJECT_A))
    assert response.status_code == 422, response.text
    return str(response.json()["detail"]["code"])


# -- submission ------------------------------------------------------------------


def test_a_job_pins_its_profile_and_takes_its_types_settings(harness: Harness) -> None:
    job = harness.job(harness.submit("extract", items_total=7))
    assert job["owner"] == "project-a"
    assert (job["state"], job["class"], job["priority"]) == ("queued", "bulk", 4)
    assert (job["sharing"], job["sealed"], job["privacy"]) == ("shareable", False, "standard")
    assert job["pin"]["profile"] == "beta"
    assert len(job["pin"]["profile_sha"]) == 16
    assert job["pin"]["args"]
    assert job["pin"]["image_id"] is None  # pinned at the first lease
    Worker(harness, job["id"]).granted()
    assert harness.job(job["id"])["pin"]["image_id"].startswith("sha256:")


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ({"type": "nope"}, "unknown-job-type"),
        ({"type": "extract", "class": "interactive"}, "cannot-raise-priority"),
        ({"type": "extract", "class": "urgent"}, "unknown-class"),
        ({"type": "league", "sharing": "shareable"}, "cannot-loosen-sharing"),
        ({"type": "private", "ref": "synthetic#1"}, "ref-refused-for-counters-only"),
        (
            {"type": "extract", "privacy": "counters-only", "ref": "synthetic#1"},
            "ref-refused-for-counters-only",
        ),
        ({"type": "elsewhere"}, "profile-not-behind-the-dispatcher"),
        ({"type": "stale"}, "profile-not-startable"),
        (
            {"type": "night", "windows": [{"days": [0], "start": "00:00", "end": "01:00"}]},
            "windows-fixed-by-type",
        ),
    ],
)
def test_a_submission_can_only_tighten_its_type(
    harness: Harness, body: dict[str, Any], code: str
) -> None:
    assert refusal(harness, body) == code


@pytest.mark.parametrize("extra", ["command", "argv", "script", "shell"])
def test_there_is_no_shell_surface(harness: Harness, extra: str) -> None:
    assert refusal(harness, {"type": "extract", extra: "rm -rf /"}) == "invalid-request"


def test_a_submission_may_ask_for_less(harness: Harness) -> None:
    job = harness.job(
        harness.submit("checks", **{"class": "bulk"}, privacy="counters-only", sealed=True)
    )
    assert (job["priority"], job["privacy"], job["sealed"]) == (4, "counters-only", True)
    # A type's own counters-only flag cannot be lifted.
    assert harness.job(harness.submit("private", privacy="standard"))["privacy"] == "counters-only"


def test_without_a_job_types_file_nothing_can_be_submitted(harness: Harness) -> None:
    harness.settings.job_types_file.unlink()
    assert refusal(harness, {"type": "extract"}) == "unknown-job-type"


def test_a_broken_job_types_edit_keeps_the_last_good_one(harness: Harness) -> None:
    harness.submit("extract")
    harness.settings.job_types_file.write_text('{"types": {"extract": {"profile": 1}}}')
    harness.submit("extract")


def test_job_types_are_readable(harness: Harness) -> None:
    got = harness.client.get("/api/gpu/job-types", headers=auth(READ_TOKEN)).json()
    assert set(got["types"]) == set(JOB_TYPES["types"])
    assert got["types"]["league"]["class"] == "bulk"


# -- leases -----------------------------------------------------------------------


def test_parallel_leases_stop_short_of_the_reserved_slot(harness: Harness) -> None:
    bulk = [harness.worker("extract") for _ in range(4)]
    assert [w.ask()["status"] for w in bulk] == ["granted"] * 3 + ["wait"]
    assert harness.worker("smoke").ask()["status"] == "granted"


def test_a_wide_job_gets_the_free_slots_and_claims_no_more(harness: Harness) -> None:
    wide = harness.worker("wide")
    assert wide.ask()["slots"] == 3
    for item in ("a", "b", "c"):
        assert wide.claim(item).json() == {"status": "claimed"}
    assert wide.claim("a").json() == {"status": "claimed"}
    assert wide.claim("d").json()["detail"]["code"] == "claim-limit"


def test_the_lease_says_which_headers_to_send(harness: Harness) -> None:
    answer = harness.worker("checks").ask()
    assert answer["request_headers"]["X-Job-Class"] == "scheduled"
    assert len(answer["request_headers"]["X-Job-Lease"]) >= 32
    assert (answer["heartbeat_ttl_s"], answer["grace_s"]) == (60, 60)


def test_the_lease_secret_appears_nowhere_a_reader_can_see(harness: Harness) -> None:
    worker = harness.worker("league")
    worker.ask()
    seen = ""
    for path in (
        "/api/gpu/queue",
        "/api/gpu/events?follow=false",
        f"/api/gpu/jobs/{worker.job_id}",
    ):
        seen += harness.client.get(path, headers=auth(READ_TOKEN)).text
    assert worker.secret not in seen
    assert worker.secret not in harness.settings.dispatch_hold_file.read_text()


def test_a_job_has_one_live_lease(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    again = harness.client.post(f"/api/gpu/jobs/{worker.job_id}/lease", headers=auth(PROJECT_A))
    assert (again.status_code, again.json()["detail"]["code"]) == (409, "lease-held")


def test_a_job_nobody_asks_for_holds_no_slot_and_preempts_no_one(harness: Harness) -> None:
    harness.slots = 1
    harness.submit("smoke")
    bulk = harness.worker("extract").granted()
    urgent = harness.worker("smoke")
    assert urgent.ask()["status"] == "wait"
    assert bulk.beat()["should_yield"]
    harness.advance(31)  # it stopped asking
    assert bulk.beat()["should_yield"] is False
    assert ("yield-withdrawn", None) in harness.events(bulk.job_id)


def test_yield_release_and_resume(harness: Harness) -> None:
    harness.slots = 1
    bulk = harness.worker("extract", items_total=2).granted()
    bulk.do("item-1")
    urgent = harness.worker("smoke")
    assert urgent.ask()["status"] == "wait"
    assert harness.job(bulk.job_id)["state"] == "yielding"
    assert bulk.claim("item-2").json()["status"] == "yield"
    asked = bulk.h.client.get(
        f"/api/gpu/leases/{bulk.lease_id}/should-yield", headers=auth(PROJECT_A)
    )
    assert asked.json()["should_yield"] is True
    assert bulk.release().json() == {"status": "queued"}
    assert bulk.ask()["status"] == "wait"  # the preemptor goes first
    assert urgent.ask()["status"] == "granted"
    urgent.done()
    Worker(harness, bulk.job_id).granted()


def test_should_yield_does_not_extend_the_lease(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    path = f"/api/gpu/leases/{worker.lease_id}/should-yield"
    harness.advance(40)
    assert harness.client.get(path, headers=auth(PROJECT_A)).status_code == 200
    harness.advance(21)
    assert harness.client.get(path, headers=auth(PROJECT_A)).status_code == 409


def test_done_needs_every_declared_item_and_no_open_claim(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=2).granted()
    worker.claim("item-1")
    assert worker.done().json()["detail"]["code"] == "claims-outstanding"
    worker.commit("item-1", ok=False)
    assert worker.done().json()["detail"]["code"] == "items-remaining"
    worker.do("item-2")
    assert worker.done().json() == {"status": "done"}
    job = harness.job(worker.job_id)
    assert (job["state"], job["items"]["ok"], job["items"]["failed"]) == ("done", 1, 1)
    assert Worker(harness, worker.job_id).ask() == {"status": "done"}


def test_a_worker_can_declare_a_job_failed(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=5).granted()
    worker.claim("item-1")
    assert worker.done(failed=True).json() == {"status": "failed"}
    assert harness.job(worker.job_id)["items"]["claimed"] == 0


def test_a_commit_needs_a_claim(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    assert worker.commit("never-claimed").json()["detail"]["code"] == "not-claimed"


def test_state_survives_a_manager_restart(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=2).granted()
    worker.do("item-1")
    worker.claim("item-2")
    harness.restart_manager()
    assert worker.beat()["state"] == "active"
    assert worker.commit("item-2").json() == {"status": "committed"}
    assert worker.commit("item-1").json() == {"status": "duplicate"}


# -- the box ------------------------------------------------------------------------


def test_no_lease_without_the_pinned_profile_running(harness: Harness) -> None:
    worker = harness.worker("extract")
    harness.docker.containers.clear()
    harness.advance(6)  # past the probe cache
    assert worker.ask()["reason"] == "profile-not-loaded"


def test_no_lease_when_the_engine_cannot_be_asked(harness: Harness) -> None:
    harness.slots = None
    assert harness.worker("extract").ask()["reason"] == "engine-unreachable"


def test_a_changed_profile_is_refused(harness: Harness) -> None:
    worker = harness.worker("extract")
    harness.settings.profiles_dir.joinpath("beta.args").write_text(
        "-m /models/model-a.gguf\n--port 8081\n--parallel 8\n"
    )
    harness.docker.containers.clear()
    harness.client.post("/api/instances/beta/start", headers=auth(OPERATE_TOKEN))
    harness.advance(6)
    assert worker.ask()["reason"] == "profile-changed"


# -- queue modes ---------------------------------------------------------------------


def test_serial_mode_is_one_lease_one_request(harness: Harness) -> None:
    first, second = harness.worker("wide"), harness.worker("extract")
    assert first.ask()["slots"] == 3
    set_mode(harness, "serial")
    hold = json.loads(harness.settings.dispatch_hold_file.read_text())
    assert (hold["serial"], hold["holder_sha256"]) == (True, None)
    assert second.ask()["reason"] == "serial-mode"
    set_mode(harness, "parallel")
    assert not harness.settings.dispatch_hold_file.exists()


def test_switching_to_serial_asks_all_but_one_to_yield(harness: Harness) -> None:
    older, newer = harness.worker("extract").granted(), harness.worker("extract")
    harness.advance(1)
    newer.granted()
    set_mode(harness, "serial")
    assert older.beat()["should_yield"] is False
    assert newer.beat()["reason"] == "serial-mode"
    set_mode(harness, "parallel")
    assert newer.beat()["should_yield"] is False


@pytest.mark.parametrize("sealed", [False, True])
def test_a_wide_exclusive_job_claims_its_slots_and_holds_that_many(
    harness: Harness, sealed: bool
) -> None:
    job = harness.worker("matchplay", sealed=sealed)
    assert job.ask()["slots"] == 3
    hold = hold_file(harness)
    assert (hold["serial"], hold["slots"]) == (False, 3)
    harness.proxy_says()
    assert job.beat()["state"] == "active"
    for i in range(3):
        assert job.claim(f"match-{i}").json()["status"] == "claimed"
    assert job.claim("match-3").json()["detail"]["code"] == "claim-limit"
    assert harness.worker("smoke").ask()["reason"] == "exclusive-running"


def test_a_one_slot_hold_is_written_as_before(harness: Harness) -> None:
    """A proxy not yet restarted rejects unknown fields: only a wide hold has one."""
    harness.worker("league").ask()
    hold = hold_file(harness)
    assert hold["serial"] is True
    assert "slots" not in hold


def test_serial_mode_narrows_a_running_exclusive_job_to_one_request(harness: Harness) -> None:
    job = harness.worker("matchplay")
    job.ask()
    set_mode(harness, "serial")
    hold = hold_file(harness)
    assert hold["serial"] is True
    assert "slots" not in hold
    set_mode(harness, "parallel")
    assert hold_file(harness)["slots"] == 3


def test_serial_mode_leaves_a_sealed_exclusive_jobs_concurrency_alone(harness: Harness) -> None:
    """Its timing is measured at the concurrency it was granted."""
    job = harness.worker("matchplay", sealed=True)
    job.ask()
    set_mode(harness, "serial")
    assert hold_file(harness)["slots"] == 3


def test_an_exclusive_job_leased_in_serial_mode_gets_one_slot(harness: Harness) -> None:
    set_mode(harness, "serial")
    assert harness.worker("matchplay", sealed=True).ask()["slots"] == 1
    assert hold_file(harness)["serial"] is True


def test_the_queue_shows_a_wide_exclusive_job_as_parallel(harness: Harness) -> None:
    harness.worker("matchplay").ask()
    queue = harness.client.get("/api/gpu/queue", headers=auth(READ_TOKEN)).json()
    assert queue["effective_mode"] == "parallel"


def test_the_queue_shows_the_effective_mode(harness: Harness) -> None:
    def queue() -> dict[str, Any]:
        return dict(harness.client.get("/api/gpu/queue", headers=auth(READ_TOKEN)).json())

    assert (queue()["mode"], queue()["effective_mode"]) == ("parallel", "parallel")
    harness.worker("league").ask()
    assert (queue()["mode"], queue()["effective_mode"]) == ("parallel", "serial")
    assert queue()["reserved_interactive_slots"] == 1


def test_an_exclusive_job_yields_to_waiting_chat_and_waits_for_it(harness: Harness) -> None:
    league = harness.worker("league")
    league.ask()
    harness.proxy_says()
    assert league.beat()["state"] == "active"
    harness.proxy_says(waiting=4)  # a batch request waits: no reason to move
    assert league.beat()["should_yield"] is False
    harness.proxy_says(waiting=1)
    told = league.beat()
    assert (told["reason"], told["deadline_s"]) == ("interactive-waiting", 900)
    assert league.release().status_code == 200
    harness.proxy_says(waiting=1)
    assert league.ask()["reason"] == "interactive-waiting"
    harness.proxy_says()
    assert league.ask()["status"] == "draining"


def test_an_urgent_exclusive_job_clears_the_gpu(harness: Harness) -> None:
    harness.settings.job_types_file.write_text(
        json.dumps(
            {
                "types": {
                    **JOB_TYPES["types"],
                    "timed": {"profile": "beta", "class": "interactive", "sharing": "exclusive"},
                }
            }
        )
    )
    first, second = harness.worker("extract").granted(), harness.worker("spike").granted()
    timed = harness.worker("timed")
    assert timed.ask()["reason"] == "exclusive-pending"
    assert first.beat()["should_yield"]
    assert second.beat()["should_yield"]
    first.release()
    second.release()
    assert timed.ask()["status"] == "draining"


# -- the hold the proxy reads --------------------------------------------------------


def hold_file(h: Harness) -> dict[str, Any]:
    return dict(json.loads(h.settings.dispatch_hold_file.read_text()))


def test_an_exclusive_hold_expires_with_the_lease(harness: Harness) -> None:
    league = harness.worker("league")
    league.ask()
    assert hold_file(harness)["expires_at"] == harness.clock.now + 120
    harness.advance(50)
    league.beat()
    assert hold_file(harness)["expires_at"] == harness.clock.now + 120
    league.release()
    assert not harness.settings.dispatch_hold_file.exists()


def test_a_yielding_exclusive_hold_expires_no_later_than_the_grace(harness: Harness) -> None:
    harness.settings.job_types_file.write_text(
        json.dumps(
            {
                "types": {
                    "quick": {
                        "profile": "beta",
                        "class": "bulk",
                        "sharing": "exclusive",
                        "grace_s": 10,
                        "heartbeat_ttl_s": 600,
                    }
                }
            }
        )
    )
    job = harness.worker("quick")
    job.ask()
    job.cancel()
    assert hold_file(harness)["expires_at"] == harness.clock.now + 10


# -- windows, cancel, pinned ----------------------------------------------------------


def clock_at(h: Harness, hour: int) -> None:
    h.clock.now = datetime(2026, 11, 30, hour, 0, tzinfo=ZoneInfo("Europe/Prague")).timestamp()


def test_a_windowed_job_starts_and_yields_with_its_window(harness: Harness) -> None:
    clock_at(harness, 12)
    night = harness.worker("night")
    assert night.ask()["reason"] == "outside-window"
    clock_at(harness, 23)
    night.granted()
    harness.clock.now += 7 * 3600 - 30
    # The old lease lapsed overnight: take a new one right before the window shuts.
    night = Worker(harness, night.job_id)
    night.granted()
    harness.advance(40)
    assert night.beat()["reason"] == "window-closed"


def test_cancel_a_queued_job(harness: Harness) -> None:
    worker = harness.worker("extract")
    assert worker.cancel().json()["state"] == "cancelled"
    assert worker.ask() == {"status": "cancelled"}


def test_cancel_a_running_job_between_items_even_a_sealed_one(harness: Harness) -> None:
    worker = harness.worker("extract", sealed=True).granted()
    worker.claim("item-1")
    assert worker.cancel().json()["state"] == "yielding"
    assert worker.beat()["reason"] == "cancelled"
    assert worker.commit("item-1").json() == {"status": "committed"}
    assert worker.claim("item-2").json()["status"] == "yield"
    assert worker.release().json() == {"status": "cancelled"}


def test_a_cancelled_job_whose_worker_ignores_it_ends_after_the_grace(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    worker.cancel()
    harness.advance(40)
    worker.beat()
    harness.advance(21)
    assert worker.heartbeat().status_code == 409
    assert harness.job(worker.job_id)["state"] == "cancelled"


def test_pinned_mode_admits_no_batch_work(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    waiting = harness.worker("extract")
    pin_box(harness)
    for path, body in (
        ("/api/gpu/jobs", {"type": "extract"}),
        (f"/api/gpu/jobs/{waiting.job_id}/lease", None),
    ):
        response = harness.client.post(path, json=body, headers=auth(PROJECT_A))
        assert response.status_code == 423, path
    mode = harness.client.put("/api/gpu/mode", json={"mode": "serial"}, headers=auth(ADMIN_TOKEN))
    assert mode.status_code == 423
    assert worker.beat()["reason"] == "pinned"
    assert waiting.cancel().status_code == 200


# -- ledger, history, prediction --------------------------------------------------------


def test_the_ledger_records_the_life_of_a_job(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=1).granted()
    worker.do("item-1")
    worker.done()
    assert [e for e, _ in harness.events(worker.job_id)] == ["submit", "lease", "commit", "done"]


def test_events_stream_and_resume_from_the_last_id(harness: Harness) -> None:
    harness.worker("extract").granted()
    first = harness.client.get("/api/gpu/events?follow=false", headers=auth(READ_TOKEN))
    assert first.headers["content-type"].startswith("text/event-stream")
    assert "event: submit" in first.text
    assert "id: 2\nevent: lease" in first.text
    later = harness.client.get(
        "/api/gpu/events?follow=false", headers={**auth(READ_TOKEN), "Last-Event-ID": "1"}
    )
    assert "event: submit" not in later.text
    assert "event: lease" in later.text


def test_a_following_stream_ends_so_the_manager_can_restart(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "STREAM_MAX_S", 0.0)
    monkeypatch.setattr(api, "STREAM_POLL_S", 0.01)
    harness.submit("extract")
    lane = harness.client.app.state.joblane  # type: ignore[attr-defined]

    async def drain() -> str:
        return "".join([chunk async for chunk in api._stream(lane, 0, True)])

    # An endless stream fails here instead of hanging the run.
    text = asyncio.run(asyncio.wait_for(drain(), timeout=5))
    assert text.startswith("retry: ")
    assert "event: submit" in text


def test_history_measures_items_per_hour_and_predicts_the_finish(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=10).granted()
    unmeasured = harness.submit("checks", items_total=3)
    queue = harness.client.get("/api/gpu/queue", headers=auth(READ_TOKEN)).json()
    assert queue["jobs"][0]["predicted_finish"] == {"parallel": None, "serial": None}
    for n in range(4):
        worker.do(f"item-{n}", seconds=30)
    got = harness.client.get("/api/gpu/history", headers=auth(READ_TOKEN)).json()
    row = got["types"]["extract"]
    assert row["items"] == 4
    assert row["single_stream_item_s"] == pytest.approx(30)
    assert row["single_stream_items_per_h"] == pytest.approx(120)
    assert row["observed"]["1"]["mean_item_s"] == pytest.approx(30)
    # In parallel the unmeasured job would share the GPU, so neither can be timed;
    # serially the running one finishes first.
    predicted = harness.job(worker.job_id)["predicted_finish"]
    assert predicted["serial"] == pytest.approx(harness.clock.now + 6 * 30, abs=0.1)
    assert predicted["parallel"] is None
    assert harness.job(unmeasured)["predicted_finish"] == {"parallel": None, "serial": None}
    Worker(harness, unmeasured).cancel()
    alone = harness.job(worker.job_id)["predicted_finish"]
    assert alone["parallel"] == pytest.approx(harness.clock.now + 6 * 30, abs=0.1)


# -- who may do what ----------------------------------------------------------------


def test_a_project_cancels_only_its_own_job(harness: Harness) -> None:
    mine = harness.submit("extract")
    theirs = Worker(harness, mine, PROJECT_B).cancel()
    assert theirs.status_code == 403
    assert harness.job(mine)["state"] == "queued"
    admin = harness.client.post(f"/api/gpu/jobs/{mine}/cancel", headers=auth(ADMIN_TOKEN))
    assert admin.json()["state"] == "cancelled"


def test_an_operate_token_cancels_only_its_own(harness: Harness) -> None:
    mine = harness.submit("extract")
    response = harness.client.post(f"/api/gpu/jobs/{mine}/cancel", headers=auth(OPERATE_TOKEN))
    assert response.status_code == 403


def test_a_project_cannot_work_another_projects_lease(harness: Harness) -> None:
    owner = harness.worker("extract").granted()
    owner.claim("item-1")
    thief = Worker(harness, owner.job_id, PROJECT_B)
    thief.lease_id = owner.lease_id
    assert thief._post(f"/jobs/{owner.job_id}/lease").status_code == 403
    for call in (
        thief.heartbeat(),
        thief.claim("item-2"),
        thief.commit("item-1"),
        thief.release(),
        thief.done(),
    ):
        assert call.status_code == 404
    assert owner.commit("item-1").json() == {"status": "committed"}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/api/converge"),
        ("post", "/api/instances/beta/stop"),
        ("post", "/api/instances/alpha/start"),
        ("post", "/api/instances/alpha/run"),
        ("post", "/api/catalog/sync"),
        ("post", "/api/models/verify"),
        ("post", "/api/pinned"),
        ("put", "/api/gpu/mode"),
    ],
)
def test_a_jobs_token_cannot_operate_the_box(harness: Harness, method: str, path: str) -> None:
    before = len(harness.docker.calls)
    response = harness.client.request(
        method,
        path,
        json={"pinned": True, "reason": "synthetic", "mode": "serial"},
        headers=auth(PROJECT_A),
    )
    assert response.status_code == 403, response.text
    assert len(harness.docker.calls) == before


def test_the_scope_chain_gains_jobs_and_loses_nothing() -> None:
    def grants(held: Scope) -> set[Scope]:
        actor = Actor("synthetic", frozenset({held}))
        return {s for s in Scope if actor.grants(s)}

    assert grants(Scope.READ) == {Scope.READ}
    assert grants(Scope.JOBS) == {Scope.JOBS, Scope.READ}
    assert grants(Scope.OPERATE) == {Scope.OPERATE, Scope.JOBS, Scope.READ}
    assert grants(Scope.ADMIN) == set(Scope)


def test_a_read_token_reads_the_board_and_submits_nothing(harness: Harness) -> None:
    for path in ("/api/gpu/queue", "/api/gpu/history", "/api/gpu/job-types"):
        assert harness.client.get(path, headers=auth(READ_TOKEN)).status_code == 200
        assert harness.client.get(path).status_code == 401
    response = harness.client.post(
        "/api/gpu/jobs", json={"type": "extract"}, headers=auth(READ_TOKEN)
    )
    assert response.status_code == 403


@pytest.mark.parametrize("token", [OPERATE_TOKEN, ADMIN_TOKEN])
def test_operate_and_admin_tokens_can_run_jobs_too(harness: Harness, token: str) -> None:
    harness.worker("extract", token).granted()


def test_owner_and_admin_calls_are_audited(harness: Harness) -> None:
    mine = harness.submit("extract")
    Worker(harness, mine, PROJECT_B).cancel()
    set_mode(harness, "serial")
    refusal(harness, {"type": "nope"})
    rows = harness.client.get("/api/audit?limit=50", headers=auth(READ_TOKEN)).json()
    got = {(r["actor"], r["action"], r["outcome"]) for r in rows}
    assert ("project-a", "gpu:submit", "ok") in got
    assert ("project-a", "gpu:submit", "refused: unknown-job-type") in got
    assert ("project-b", "gpu:cancel", "refused: not-your-job") in got
    assert ("root", "gpu:mode", "ok") in got
