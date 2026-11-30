# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The job-lane harness: a tmp manager with the resident profile "running" on
the fake docker, a hand-wound clock, a scripted engine and request lane, and a
worker that talks to ``/api/gpu`` exactly as a client library would. All names
are synthetic."""

import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from gpudrome.auth import hash_token
from gpudrome.dispatch import hold as holds
from gpudrome.joblane.service import JobLane
from gpudrome.settings import Settings
from tests.conftest import ADMIN_TOKEN, OPERATE_TOKEN, FakeDocker, auth

PROJECT_A = "test-project-a-token"
PROJECT_B = "test-project-b-token"

JOB_TYPES: dict[str, Any] = {
    "types": {
        "extract": {"profile": "beta", "class": "bulk", "grace_s": 60},
        "spike": {"profile": "beta", "class": "adhoc"},
        "checks": {"profile": "beta", "class": "scheduled"},
        "smoke": {"profile": "beta", "class": "interactive"},
        "wide": {"profile": "beta", "class": "bulk", "request": {"in_flight": 4}},
        "league": {
            "profile": "beta",
            "class": "bulk",
            "sharing": "exclusive",
            "grace_s": 900,
            "heartbeat_ttl_s": 120,
        },
        "matchplay": {
            "profile": "beta",
            "class": "bulk",
            "sharing": "exclusive",
            "request": {"in_flight": 4},
        },
        "private": {"profile": "beta", "class": "bulk", "privacy": "counters-only"},
        "night": {
            "profile": "beta",
            "class": "bulk",
            "windows": [{"days": [0, 1, 2, 3, 4, 5, 6], "start": "22:00", "end": "06:00"}],
        },
        "elsewhere": {"profile": "alpha", "class": "bulk"},
        "stale": {"profile": "broken", "class": "bulk"},
    }
}


class Clock:
    def __init__(self) -> None:
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


class Harness:
    def __init__(self, client: TestClient, settings: Settings, docker: FakeDocker) -> None:
        self.client = client
        self.settings = settings
        self.docker = docker
        self.clock = Clock()
        self.slots: int | None = 4
        self.restart_manager()

    def restart_manager(self) -> None:
        """A fresh JobLane over the same files: what a manager restart is."""
        self.client.app.state.joblane = JobLane(  # type: ignore[attr-defined]
            self.settings, clock=self.clock, slots_probe=lambda _url: self.slots
        )

    def advance(self, seconds: float) -> None:
        self.clock.now += seconds

    def proxy_says(self, *, others: int = 0, waiting: int | None = None) -> None:
        """Stand in for the proxy: apply whatever hold is written and report."""
        hold = holds.HoldFile(self.settings.dispatch_hold_file).current(self.clock.now)
        holds.write_ack(
            self.settings.dispatch_ack_file,
            holds.Ack(
                ts=self.clock.now,
                hold_id=None if hold is None else hold.id,
                others_active=others,
                waiting_min_priority=waiting,
            ),
        )

    def submit(self, type_: str, token: str = PROJECT_A, **body: Any) -> str:
        response = self.client.post(
            "/api/gpu/jobs", json={"type": type_, **body}, headers=auth(token)
        )
        assert response.status_code == 201, response.text
        return str(response.json()["id"])

    def job(self, job_id: str) -> dict[str, Any]:
        response = self.client.get(f"/api/gpu/jobs/{job_id}", headers=auth(PROJECT_A))
        assert response.status_code == 200, response.text
        return dict(response.json())

    def events(self, job_id: str | None = None) -> list[tuple[str, str | None]]:
        rows = self.client.app.state.joblane.events(0, 10_000)  # type: ignore[attr-defined]
        return [(r["event"], r["reason"]) for r in rows if job_id in (None, r["job_id"])]

    def worker(self, type_: str, token: str = PROJECT_A, **body: Any) -> "Worker":
        return Worker(self, self.submit(type_, token, **body), token)


class Worker:
    def __init__(self, harness: Harness, job_id: str, token: str = PROJECT_A) -> None:
        self.h = harness
        self.job_id = job_id
        self.token = token
        self.lease_id = ""
        self.secret = ""

    def _post(self, path: str, body: dict[str, Any] | None = None) -> Response:
        url = f"/api/gpu{path}"
        response: Response = self.h.client.post(url, json=body, headers=auth(self.token))
        return response

    def ask(self) -> dict[str, Any]:
        response = self._post(f"/jobs/{self.job_id}/lease")
        assert response.status_code == 200, response.text
        answer = dict(response.json())
        if "lease_id" in answer:
            self.lease_id = answer["lease_id"]
            self.secret = answer["request_headers"]["X-Job-Lease"]
        return answer

    def granted(self) -> "Worker":
        answer = self.ask()
        assert answer["status"] == "granted", answer
        return self

    def heartbeat(self) -> Response:
        return self._post(f"/leases/{self.lease_id}/heartbeat")

    def beat(self) -> dict[str, Any]:
        response = self.heartbeat()
        assert response.status_code == 200, response.text
        return dict(response.json())

    def claim(self, item: str) -> Response:
        return self._post(f"/leases/{self.lease_id}/claim", {"item": item})

    def commit(self, item: str, **extra: Any) -> Response:
        return self._post(f"/leases/{self.lease_id}/commit", {"item": item, **extra})

    def do(self, item: str, seconds: float = 0.0) -> str:
        """Claim, process for *seconds*, commit."""
        claimed = self.claim(item)
        assert claimed.status_code == 200, claimed.text
        if claimed.json()["status"] != "claimed":
            return str(claimed.json()["status"])
        self.h.advance(seconds)
        response = self.commit(item)
        assert response.status_code == 200, response.text
        return str(response.json()["status"])

    def release(self) -> Response:
        return self._post(f"/leases/{self.lease_id}/release")

    def done(self, *, failed: bool = False) -> Response:
        return self._post(f"/leases/{self.lease_id}/done", {"failed": failed})

    def cancel(self) -> Response:
        return self._post(f"/jobs/{self.job_id}/cancel")


@pytest.fixture
def harness(serving_setup: Settings, client: TestClient, fake_docker: FakeDocker) -> Harness:
    st = serving_setup
    tokens = json.loads(st.tokens_file.read_text())
    tokens += [
        {"name": "project-a", "token_sha256": hash_token(PROJECT_A), "scopes": ["jobs"]},
        {"name": "project-b", "token_sha256": hash_token(PROJECT_B), "scopes": ["jobs"]},
    ]
    st.tokens_file.write_text(json.dumps(tokens))
    st.job_types_file.write_text(json.dumps(JOB_TYPES))
    started = client.post("/api/instances/beta/start", headers=auth(OPERATE_TOKEN))
    assert started.status_code == 200, started.text
    return Harness(client, st, fake_docker)


def set_mode(h: Harness, mode: str) -> None:
    response = h.client.put("/api/gpu/mode", json={"mode": mode}, headers=auth(ADMIN_TOKEN))
    assert response.status_code == 200, response.text


def pin_box(h: Harness) -> None:
    h.settings.pinned_file.write_text(json.dumps({"pinned": True, "reason": "synthetic"}))
