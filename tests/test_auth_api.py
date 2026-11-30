# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Auth: fail-closed, scope enforcement, pinned-mode confirm two-step."""

from pathlib import Path

from fastapi.testclient import TestClient

from gpudrome.app import create_app
from gpudrome.settings import Settings
from tests.conftest import ADMIN_TOKEN, READ_TOKEN, auth


def test_healthz_is_open(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200


def test_api_requires_token(client: TestClient) -> None:
    assert client.get("/api/status").status_code == 401


def test_unknown_token_403(client: TestClient) -> None:
    assert client.get("/api/status", headers=auth("nope")).status_code == 403


def test_fail_closed_without_tokens_file(tmp_path: Path) -> None:
    """No tokens.json -> every scoped endpoint denies, even with some token."""
    client = TestClient(create_app(Settings(data_root=tmp_path)))
    assert client.get("/api/status", headers=auth(READ_TOKEN)).status_code == 403


def test_read_scope_ok_but_admin_denied(client: TestClient) -> None:
    assert client.get("/api/status", headers=auth(READ_TOKEN)).status_code == 200
    resp = client.post(
        "/api/pinned",
        json={"pinned": True, "reason": "x"},
        headers=auth(READ_TOKEN),
    )
    assert resp.status_code == 403


def test_pinned_confirm_two_step_and_audit(client: TestClient) -> None:
    body = {"pinned": True, "reason": "demo rehearsal"}
    first = client.post("/api/pinned", json=body, headers=auth(ADMIN_TOKEN))
    assert first.status_code == 409
    detail = first.json()["detail"]
    assert detail["confirm_required"] is True

    second = client.post(
        "/api/pinned",
        json=body,
        headers={**auth(ADMIN_TOKEN), "X-Confirm": detail["confirm"]},
    )
    assert second.status_code == 200
    assert second.json()["pinned"] is True

    status = client.get("/api/status", headers=auth(READ_TOKEN)).json()
    assert status["pinned"]["pinned"] is True

    trail = client.get("/api/audit", headers=auth(READ_TOKEN)).json()
    outcomes = [(e["action"], e["outcome"]) for e in trail]
    assert ("pinned:True", "ok") in outcomes
    assert ("pinned:True", "confirm-required") in outcomes


def test_confirm_token_is_action_bound(client: TestClient) -> None:
    """A confirm token minted for pin-on must not authorize pin-off."""
    on = client.post("/api/pinned", json={"pinned": True, "reason": "x"}, headers=auth(ADMIN_TOKEN))
    token = on.json()["detail"]["confirm"]
    off = client.post(
        "/api/pinned",
        json={"pinned": False, "reason": "x"},
        headers={**auth(ADMIN_TOKEN), "X-Confirm": token},
    )
    assert off.status_code == 409
