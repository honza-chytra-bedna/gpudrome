# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The job lane's five planted failures. Each was watched red with its
fault planted before the code was trusted."""

import json
import logging
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from tests.conftest import READ_TOKEN, auth
from tests.test_joblane_support import PROJECT_A, Harness, Worker, harness, set_mode

__all__ = ["harness"]


def committed_rows(h: Harness) -> list[tuple[str, str]]:
    with closing(sqlite3.connect(h.settings.joblane_db)) as conn:
        return conn.execute(
            "SELECT job_id, item FROM items WHERE state != 'claimed' ORDER BY item"
        ).fetchall()


def commit_events(h: Harness, job_id: str) -> int:
    return [e for e, _ in h.events(job_id)].count("commit")


# -- 1. a worker that ignores yield ----------------------------------------------


def test_a_worker_ignoring_yield_is_cut_off_and_redoes_at_most_one_item(
    harness: Harness,
) -> None:
    harness.slots = 1
    ignorer = harness.worker("extract", items_total=4).granted()
    processed: list[str] = []
    assert ignorer.do("item-1") == "committed"
    processed.append("item-1")
    assert ignorer.claim("item-2").json()["status"] == "claimed"

    urgent = harness.worker("checks")
    assert urgent.ask() == {"status": "wait", "reason": "no-free-slot", "retry_after_s": 5}
    told = ignorer.beat()
    assert (told["should_yield"], told["reason"], told["deadline_s"]) == (True, "preempted", 60)
    # The item in hand may still finish inside the grace period; the next may not
    # be started.
    assert ignorer.claim("item-3").json() == {"status": "yield", "reason": "preempted"}

    # It ignores all that and keeps "working", heartbeating faithfully.
    for _ in range(3):
        harness.advance(19)
        assert ignorer.beat()["should_yield"]
        assert urgent.ask()["status"] == "wait"
    harness.advance(4)  # 61 s since it was asked

    refused = ignorer.commit("item-2")
    assert (refused.status_code, refused.json()["detail"]["code"]) == (409, "lease-revoked")
    for call in (ignorer.heartbeat(), ignorer.claim("item-3"), ignorer.done(), ignorer.release()):
        assert call.status_code == 409
    assert ("preempt", "preempted") in harness.events(ignorer.job_id)
    assert urgent.ask()["status"] == "granted"
    assert urgent.done().status_code == 200

    resumed = Worker(harness, ignorer.job_id).granted()
    redone = []
    for item in ("item-1", "item-2", "item-3", "item-4"):
        outcome = resumed.do(item)
        if outcome == "committed":
            redone.append(item)
        else:
            assert outcome == "done"
    assert redone == ["item-2", "item-3", "item-4"]  # only item-2 was worked twice
    assert resumed.commit("item-2").json() == {"status": "duplicate"}
    rows = [r for r in committed_rows(harness) if r[0] == ignorer.job_id]
    assert len(rows) == len(set(rows)) == 4
    assert commit_events(harness, ignorer.job_id) == 4
    assert resumed.done().json() == {"status": "done"}


def test_a_dead_workers_claim_is_released_when_its_heartbeat_stops(harness: Harness) -> None:
    dead = harness.worker("extract").granted()
    assert dead.claim("item-1").json()["status"] == "claimed"
    harness.advance(61)
    heir = Worker(harness, dead.job_id).granted()
    assert ("expire", "heartbeat-missed") in harness.events(dead.job_id)
    assert dead.commit("item-1").json()["detail"]["code"] == "lease-expired"
    assert heir.do("item-1") == "committed"
    assert len(committed_rows(harness)) == 1


def test_a_commit_is_idempotent_by_item_id(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=1).granted()
    assert worker.do("item-1") == "committed"
    for _ in range(3):
        assert worker.commit("item-1").json() == {"status": "duplicate"}
    assert worker.claim("item-1").json() == {"status": "done"}
    assert harness.job(worker.job_id)["items"] == {"total": 1, "ok": 1, "failed": 0, "claimed": 0}
    assert commit_events(harness, worker.job_id) == 1


def test_a_committed_item_cannot_be_rewritten_even_in_the_database(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    worker.do("item-1")
    with closing(sqlite3.connect(harness.settings.joblane_db)) as conn:
        for sql in ("UPDATE items SET state = 'claimed'", "DELETE FROM items"):
            with pytest.raises(sqlite3.IntegrityError, match="final"):
                conn.execute(sql)
        for sql in ("UPDATE events SET event = 'x'", "DELETE FROM events"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(sql)


# -- 2. a kill mid-commit ------------------------------------------------------------

# Commits one item, dying between the item's row and the ledger event.
KILLED_COMMIT = """
import os, sys
from pathlib import Path
from gpudrome.joblane.service import JobLane
from gpudrome.joblane.store import Tx
from gpudrome.settings import Settings

root, lease_id, now = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
record = Tx.event
def die_before_the_ledger(self, ts, event, *args, **kwargs):
    if event == "commit":
        os._exit(9)
    record(self, ts, event, *args, **kwargs)
Tx.event = die_before_the_ledger
lane = JobLane(Settings(data_root=root), clock=lambda: now, slots_probe=lambda url: 4)
lane._probe = lambda config, at: (4, None)
lane.commit("project-a", lease_id, "item-1")
os._exit(0)
"""


def test_a_kill_mid_commit_leaves_no_partial_item(harness: Harness, tmp_path: Path) -> None:
    worker = harness.worker("extract", items_total=1).granted()
    assert worker.claim("item-1").json()["status"] == "claimed"
    script = tmp_path / "killed_commit.py"
    script.write_text(KILLED_COMMIT)
    child = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(script),
            str(harness.settings.data_root),
            worker.lease_id,
            str(harness.clock.now),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")},
    )
    assert child.returncode == 9, child.stderr

    # Neither half: the item is still only claimed, and the ledger knows nothing.
    assert committed_rows(harness) == []
    assert commit_events(harness, worker.job_id) == 0
    assert harness.job(worker.job_id)["items"]["claimed"] == 1
    # The worker's retry is a first commit, and the only one.
    assert worker.commit("item-1").json() == {"status": "committed"}
    assert worker.commit("item-1").json() == {"status": "duplicate"}
    assert len(committed_rows(harness)) == commit_events(harness, worker.job_id) == 1


# -- 3. an exclusive job never shares -------------------------------------------------


def running_jobs(h: Harness) -> list[dict[str, Any]]:
    response = h.client.get("/api/gpu/queue", headers=auth(READ_TOKEN))
    assert response.status_code == 200, response.text
    return [j for j in response.json()["jobs"] if j["slots"] is not None]


def test_an_exclusive_job_waits_for_an_empty_gpu_and_then_keeps_it(harness: Harness) -> None:
    early = harness.worker("extract").granted()
    league = harness.worker("league")
    assert league.ask()["reason"] == "exclusive-pending"
    harness.advance(1)  # arrival order decides between equals
    late = harness.worker("extract")
    assert late.ask()["reason"] == "exclusive-pending"
    assert [j["id"] for j in running_jobs(harness)] == [early.job_id]
    assert early.done().status_code == 200

    assert late.ask()["reason"] == "exclusive-pending"
    started = league.ask()
    # Not yet: the request lane has not confirmed it holds everyone else off.
    assert (started["status"], started["slots"]) == ("draining", 1)
    assert league.claim("match-1").json()["detail"]["code"] == "lease-draining"
    harness.proxy_says(others=1)  # a request admitted earlier is still running
    assert league.beat()["state"] == "draining"
    harness.proxy_says(others=0)
    assert league.beat()["state"] == "active"
    assert league.do("match-1") == "committed"

    for kind in ("extract", "checks", "smoke", "league"):
        other = harness.worker(kind, PROJECT_A)
        assert other.ask() == {"status": "wait", "reason": "exclusive-running", "retry_after_s": 5}
        assert [j["id"] for j in running_jobs(harness)] == [league.job_id]


def test_an_exclusive_job_does_not_start_while_the_proxy_is_silent(harness: Harness) -> None:
    league = harness.worker("league")
    assert league.ask()["status"] == "draining"
    for _ in range(3):
        harness.advance(30)
        assert league.beat()["state"] == "draining"


def test_a_stale_or_foreign_ack_does_not_start_an_exclusive_job(harness: Harness) -> None:
    league = harness.worker("league")
    harness.proxy_says(others=0)  # before the hold existed: names no hold
    assert league.ask()["status"] == "draining"
    assert league.beat()["state"] == "draining"
    harness.proxy_says(others=0)
    harness.advance(30)  # heard too long ago
    assert league.beat()["state"] == "draining"


def test_a_job_submitted_as_exclusive_never_shares_either(harness: Harness) -> None:
    first = harness.worker("extract", sharing="exclusive")
    assert first.ask()["status"] == "draining"
    assert harness.worker("smoke").ask()["reason"] == "exclusive-running"


# -- 4. a sealed job is never preempted ----------------------------------------------


@pytest.mark.parametrize("urgent", ["checks", "smoke"])
def test_a_sealed_job_is_never_preempted(harness: Harness, urgent: str) -> None:
    harness.slots = 1
    sealed = harness.worker("extract", sealed=True).granted()
    rival = harness.worker(urgent)
    for _ in range(20):  # far past any grace period
        assert rival.ask()["status"] == "wait"
        told = sealed.beat()
        assert (told["should_yield"], told["reason"]) == (False, None)
        harness.advance(20)
    assert sealed.do("item-1") == "committed"
    assert not {"yield", "preempt"} & {e for e, _ in harness.events(sealed.job_id)}


def test_a_sealed_job_ignores_serial_mode_window_pin_and_waiting_chat(harness: Harness) -> None:
    league = harness.worker("league", sealed=True)
    assert league.ask()["status"] == "draining"
    harness.proxy_says()
    assert league.beat()["state"] == "active"
    harness.proxy_says(waiting=1)
    assert league.beat()["should_yield"] is False
    set_mode(harness, "serial")
    assert league.beat()["should_yield"] is False
    harness.settings.pinned_file.write_text(json.dumps({"pinned": True}))
    assert league.beat()["should_yield"] is False
    assert league.do("match-1") == "committed"


def test_a_sealed_job_never_resumes_or_commits_on_a_different_engine(harness: Harness) -> None:
    sealed = harness.worker("extract", sealed=True).granted()
    assert sealed.claim("item-1").json()["status"] == "claimed"
    # Same profile, same sha: the tag was rebuilt and the engine restarted on it.
    labels = harness.docker.containers["lm-beta"]["labels"]
    assert isinstance(labels, dict)
    labels["lm.image-id"] = "sha256:rebuilt-synthetic"
    harness.advance(10)

    told = sealed.beat()
    assert (told["should_yield"], told["reason"]) == (True, "profile-changed")
    refused = sealed.commit("item-1")
    assert refused.json()["detail"]["code"] == "profile-changed"
    assert sealed.release().status_code == 200
    again = Worker(harness, sealed.job_id)
    assert again.ask()["reason"] == "profile-changed"
    assert committed_rows(harness) == []


# -- 5. counters-only jobs leak nothing ----------------------------------------------

SECRETS = (
    "synthetic-secret-recording-name.m4a",
    "/synthetic/secret/path",
    "synthetic secret item content",
)


def everything_visible(h: Harness) -> str:
    seen = []
    for path in (
        "/api/gpu/queue",
        "/api/gpu/history",
        "/api/gpu/events?follow=false",
        "/api/gpu/job-types",
        "/api/audit?limit=500",
    ):
        response = h.client.get(path, headers=auth(READ_TOKEN))
        assert response.status_code == 200, response.text
        seen.append(response.text)
    return "".join(seen)


def test_counters_only_jobs_leak_no_names_or_content(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    name, path, content = SECRETS
    answers: list[str] = []
    worker = harness.worker("private", items_total=3)
    # Submission has nowhere to put a name: every free field is refused, and the
    # refusal does not repeat it.
    for body in (
        {"type": "private", "ref": "synthetic-secret-ref"},
        {"type": "private", "title": content},
        {"type": "private", content: 1},
        {"type": "private", "items_total": content},
        {"type": content},
        {"type": name},  # a well-formed name, so it gets as far as the lookup
        {"type": "private", "class": content},
    ):
        response = harness.client.post("/api/gpu/jobs", json=body, headers=auth(PROJECT_A))
        assert response.status_code == 422, response.text
        answers.append(response.text)
    worker.granted()
    for item in (name, path):
        answers.append(worker.claim(item).text)
        answers.append(worker.commit(item, tokens_in=10, tokens_out=5).text)
        answers.append(worker.commit(item).text)
        # Refused calls carry the item too.
        answers.append(worker.commit(item, result=content).text)
        answers.append(worker.claim(f"{item}{'x' * 600}").text)
    answers.append(worker.commit(content).text)  # never claimed
    answers.append(worker.claim(content).text)
    answers.append(worker.release().text)
    answers.append(worker.claim(name).text)  # after the lease
    answers.append(worker.cancel().text)

    database = b"".join(
        p.read_bytes() for p in harness.settings.registry_dir.rglob("*") if p.is_file()
    )
    visible = "".join(answers) + everything_visible(harness) + caplog.text
    for secret in (*SECRETS, "synthetic-secret-ref"):
        assert secret not in visible, secret
        assert secret.encode() not in database, secret


def test_item_ids_are_not_stored_even_for_standard_jobs(harness: Harness) -> None:
    worker = harness.worker("extract", ref="synthetic#12").granted()
    worker.do(SECRETS[0])
    assert harness.job(worker.job_id)["ref"] == "synthetic#12"
    stored = committed_rows(harness)[0][1]
    assert SECRETS[0] not in stored
    assert len(stored) == 64


def test_a_shareable_optimiser_shares_while_the_timed_league_runs_alone(
    harness: Harness,
) -> None:
    """Two reference jobs: optimiser rollouts (ad-hoc, shareable) and the
    league (bulk, exclusive, yields only between matches)."""
    gepa, other = harness.worker("spike", items_total=1700), harness.worker("extract")
    gepa.granted()
    harness.advance(1)
    league = harness.worker("league", items_total=100)
    assert league.ask()["reason"] == "exclusive-pending"
    assert gepa.beat()["should_yield"] is False  # the less urgent job just waits
    assert gepa.do("rollout-1") == "committed"
    assert gepa.release().status_code == 200
    harness.advance(31)  # the league's worker is away: sharing resumes

    gepa.granted()
    other.granted()
    assert sorted(j["type"] for j in running_jobs(harness)) == ["extract", "spike"]
    assert gepa.release().status_code == 200
    assert other.release().status_code == 200

    assert league.ask()["status"] == "draining"
    harness.proxy_says()
    assert league.beat()["state"] == "active"
    assert other.ask()["reason"] == "exclusive-running"
    assert [j["type"] for j in running_jobs(harness)] == ["league"]
    assert league.claim("match-1").json()["status"] == "claimed"

    # GEPA is more urgent: the league is asked to go, but only between matches,
    # and nobody joins it meanwhile.
    assert gepa.ask()["reason"] == "exclusive-running"
    assert league.beat()["reason"] == "preempted"
    harness.proxy_says()
    assert [j["type"] for j in running_jobs(harness)] == ["league"]
    assert league.commit("match-1").json() == {"status": "committed"}
    assert league.claim("match-2").json()["status"] == "yield"
    assert league.release().status_code == 200
    assert gepa.ask()["status"] == "granted"
