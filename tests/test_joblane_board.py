# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""What a board reads (§4.9): per-job rate and ETA, the optional job
description and where it must never go, and who the token is."""

import json
from typing import Any

import pytest
from httpx import Response

from tests.conftest import ADMIN_TOKEN, OPERATE_TOKEN, READ_TOKEN, auth
from tests.test_joblane_support import PROJECT_A, PROJECT_B, Harness, harness, pin_box

__all__ = ["harness"]

# Synthetic, and findable in raw bytes.
CANARY = "synthetic-description-canary-7f3a"


def queued(h: Harness, job_id: str) -> dict[str, Any]:
    got = h.client.get("/api/gpu/queue", headers=auth(READ_TOKEN)).json()
    assert got["now"] == h.clock.now
    return next(dict(j) for j in got["jobs"] if j["id"] == job_id)


# -- rate and ETA --------------------------------------------------------------


def test_rate_and_eta_come_from_the_jobs_own_commits(harness: Harness) -> None:
    worker = harness.worker("extract", items_total=10).granted()
    assert queued(harness, worker.job_id)["rate"] is None
    for item in ("a", "b"):
        worker.claim(item)
        harness.advance(10)
        worker.commit(item, tokens_out=400)
    job = queued(harness, worker.job_id)
    assert job["rate"] == {"tok_s": 40.0, "items_per_h": 360.0, "sample_items": 2}
    assert job["eta_basis"] == "own-rate"
    assert job["eta"] == pytest.approx(harness.clock.now + 80)
    assert job["position"] is None


def test_the_rate_leaves_out_idle_gaps_and_counts_slots_together(harness: Harness) -> None:
    worker = harness.worker("wide").granted()
    worker.claim("a")
    worker.claim("b")
    harness.advance(10)
    worker.commit("a", tokens_out=100)
    worker.commit("b", tokens_out=100)
    worker.release()
    harness.advance(1000)  # preempted, or asleep
    worker.granted()
    worker.claim("c")
    harness.advance(10)
    worker.commit("c", tokens_out=100)
    # 300 tokens and 3 items in 20 busy seconds, not 30 and not 1020.
    assert queued(harness, worker.job_id)["rate"] == {
        "tok_s": 15.0,
        "items_per_h": 540.0,
        "sample_items": 3,
    }


def test_the_rate_covers_recent_commits_only(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    for n in range(25):
        worker.claim(f"i{n}")
        harness.advance(50 if n < 5 else 10)
        worker.commit(f"i{n}", tokens_out=100)
        worker.beat()
    rate = queued(harness, worker.job_id)["rate"]
    assert (rate["sample_items"], rate["tok_s"]) == (20, 10.0)


def test_without_token_counts_there_is_no_token_rate(harness: Harness) -> None:
    worker = harness.worker("extract").granted()
    worker.do("a", seconds=10)
    job = queued(harness, worker.job_id)
    assert job["rate"] == {"tok_s": None, "items_per_h": 360.0, "sample_items": 1}
    # No item count: no ETA, rather than a made-up one.
    assert (job["eta"], job["eta_basis"]) == (None, None)


def test_a_waiting_jobs_eta_comes_from_the_queue_model(harness: Harness) -> None:
    done = harness.worker("extract", items_total=1).granted()
    done.do("a", seconds=10)
    done.done()
    waiting = harness.submit("extract", items_total=3)
    job = queued(harness, waiting)
    assert job["eta_basis"] == "queue-model"
    assert job["eta"] == job["predicted_finish"]["parallel"]
    assert job["eta"] == pytest.approx(harness.clock.now + 30)
    ended = queued(harness, done.job_id)
    assert (ended["eta"], ended["position"]) == (None, None)


def test_predicted_finish_follows_a_bump(harness: Harness) -> None:
    seen = harness.worker("extract", items_total=1).granted()
    seen.do("a", seconds=10)
    seen.done()
    first = harness.submit("extract", items_total=3, sharing="exclusive")
    harness.advance(1)
    second = harness.submit("extract", items_total=3, sharing="exclusive")
    before = queued(harness, second)["eta"]
    harness.client.post(f"/api/gpu/jobs/{second}/bump", headers=auth(ADMIN_TOKEN))
    assert queued(harness, second)["eta"] < before
    assert queued(harness, second)["eta"] < queued(harness, first)["eta"]


# -- the description -----------------------------------------------------------


def describe(h: Harness, job_id: str, text: str | None, token: str = PROJECT_A) -> Response:
    url = f"/api/gpu/jobs/{job_id}/description"
    response: Response = h.client.put(url, json={"description": text}, headers=auth(token))
    return response


def submit(h: Harness, type_: str, **body: Any) -> Response:
    response: Response = h.client.post(
        "/api/gpu/jobs", json={"type": type_, **body}, headers=auth(PROJECT_A)
    )
    return response


def stored_bytes(h: Harness) -> bytes:
    files = h.settings.registry_dir.glob("*")
    return b"".join(p.read_bytes() for p in files if p.is_file() and p.name != "tokens.json")


def test_a_job_may_carry_a_description(harness: Harness) -> None:
    job_id = harness.submit("extract", description="Nightly extraction, synthetic")
    assert queued(harness, job_id)["description"] == "Nightly extraction, synthetic"
    assert harness.job(job_id)["description"] == "Nightly extraction, synthetic"
    assert harness.job(harness.submit("extract"))["description"] is None


def test_a_description_is_at_most_120_characters_of_one_line(harness: Harness) -> None:
    assert submit(harness, "extract", description="č" * 120).status_code == 201
    for bad in ("x" * 121, "", "two\nlines", "escape\x1b[2J", "c1\x9bcontrol"):
        response = submit(harness, "extract", description=bad)
        assert response.status_code == 422, repr(bad)
        assert not bad or bad not in response.text


@pytest.mark.parametrize(
    "body", [{"type": "private"}, {"type": "extract", "privacy": "counters-only"}]
)
def test_counters_only_refuses_a_description(harness: Harness, body: dict[str, Any]) -> None:
    response = harness.client.post(
        "/api/gpu/jobs", json={**body, "description": CANARY}, headers=auth(PROJECT_A)
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "description-refused-for-counters-only"
    assert CANARY.encode() not in stored_bytes(harness)


def test_counters_only_refuses_a_later_description(harness: Harness) -> None:
    job_id = harness.submit("private")
    response = describe(harness, job_id, CANARY)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "description-refused-for-counters-only"
    assert harness.job(job_id)["description"] is None


def test_the_description_never_enters_a_ledger(harness: Harness) -> None:
    job_id = harness.submit("extract", description=CANARY)
    describe(harness, job_id, CANARY + "-edited")
    lane = harness.client.app.state.joblane  # type: ignore[attr-defined]
    assert CANARY not in json.dumps(lane.events(0, 1000))
    audit = harness.client.get("/api/audit", headers=auth(READ_TOKEN)).json()
    assert "gpu:describe" in [a["action"] for a in audit]
    assert CANARY not in json.dumps(audit)
    stream = harness.client.get("/api/gpu/events?follow=false", headers=auth(READ_TOKEN))
    assert CANARY not in stream.text


def test_a_description_can_be_edited_and_erased_from_the_disk(harness: Harness) -> None:
    job_id = harness.submit("extract", description=CANARY)
    assert CANARY.encode() in stored_bytes(harness)
    assert describe(harness, job_id, "replacement").json()["description"] == "replacement"
    assert CANARY.encode() not in stored_bytes(harness)
    describe(harness, job_id, CANARY)
    erased = describe(harness, job_id, None)
    assert (erased.status_code, erased.json()["description"]) == (200, None)
    assert CANARY.encode() not in stored_bytes(harness)


def test_an_ended_jobs_description_can_still_be_erased(harness: Harness) -> None:
    worker = harness.worker("extract", description=CANARY)
    worker.cancel()
    assert describe(harness, worker.job_id, None).status_code == 200
    assert CANARY.encode() not in stored_bytes(harness)


def test_only_the_owner_or_an_admin_edits_a_description(harness: Harness) -> None:
    job_id = harness.submit("extract", description="mine")
    assert describe(harness, job_id, "theirs", token=PROJECT_B).status_code == 403
    assert describe(harness, job_id, "reader", token=READ_TOKEN).status_code == 403
    assert harness.job(job_id)["description"] == "mine"
    assert describe(harness, job_id, "admin", token=ADMIN_TOKEN).status_code == 200
    # The body is required: an empty one must not read as "erase".
    empty = harness.client.put(
        f"/api/gpu/jobs/{job_id}/description", json={}, headers=auth(PROJECT_A)
    )
    assert empty.status_code == 422
    assert harness.job(job_id)["description"] == "admin"


def test_pinned_mode_refuses_an_edit_but_never_an_erase(harness: Harness) -> None:
    job_id = harness.submit("extract", description=CANARY)
    pin_box(harness)
    assert describe(harness, job_id, "new text").status_code == 423
    assert describe(harness, job_id, None).status_code == 200
    assert CANARY.encode() not in stored_bytes(harness)


# -- who am I ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("token", "name", "scopes"),
    [
        (READ_TOKEN, "reader", ["read"]),
        (PROJECT_A, "project-a", ["jobs", "read"]),
        (OPERATE_TOKEN, "operator", ["operate", "jobs", "read"]),
        (ADMIN_TOKEN, "root", ["admin", "operate", "jobs", "read"]),
    ],
)
def test_whoami_expands_the_implied_scopes(
    harness: Harness, token: str, name: str, scopes: list[str]
) -> None:
    response = harness.client.get("/api/whoami", headers=auth(token))
    assert response.status_code == 200
    assert response.json() == {"name": name, "scopes": scopes}


def test_whoami_refuses_a_stranger_and_leaves_no_trace(harness: Harness) -> None:
    assert harness.client.get("/api/whoami").status_code == 401
    assert harness.client.get("/api/whoami", headers=auth("nobody")).status_code == 403
    before = harness.client.get("/api/audit", headers=auth(READ_TOKEN)).json()
    harness.client.get("/api/whoami", headers=auth(ADMIN_TOKEN))
    assert harness.client.get("/api/audit", headers=auth(READ_TOKEN)).json() == before
