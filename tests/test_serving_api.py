# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Serving-plane API: instances, drift, converge, lifecycle — scopes, the
confirm two-step, and pinned-mode blocking."""

import pytest
from fastapi.testclient import TestClient

from gpudrome.app import create_app
from gpudrome.settings import Settings
from tests.conftest import ADMIN_TOKEN, OPERATE_TOKEN, READ_TOKEN, FakeDocker, auth


def make_client(serving_setup: Settings) -> TestClient:
    return TestClient(create_app(serving_setup))


@pytest.mark.usefixtures("fake_docker")
def test_scope_hierarchy(serving_setup: Settings) -> None:
    client = make_client(serving_setup)
    # operate implies read; admin implies operate.
    assert client.get("/api/instances", headers=auth(OPERATE_TOKEN)).status_code == 200
    assert client.get("/api/drift", headers=auth(ADMIN_TOKEN)).status_code == 200
    assert client.post("/api/converge", headers=auth(ADMIN_TOKEN)).status_code == 200
    # read does NOT imply operate.
    assert client.post("/api/converge", headers=auth(READ_TOKEN)).status_code == 403


@pytest.mark.usefixtures("fake_docker")
def test_drift_reports_missing_and_blocked(serving_setup: Settings) -> None:
    client = make_client(serving_setup)
    body = client.get("/api/drift", headers=auth(READ_TOKEN)).json()
    assert body["desired"] == ["alpha"]
    assert body["start"] == ["alpha"]
    assert body["stop"] == []
    assert not body["destructive"]


def test_converge_start_only_needs_no_confirm(
    serving_setup: Settings, fake_docker: FakeDocker
) -> None:
    client = make_client(serving_setup)
    resp = client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    assert resp.status_code == 200
    body = resp.json()
    assert body["converged"] is True
    assert body["report"] == [{"action": "start", "profile": "alpha", "outcome": "ok"}]
    assert "lm-alpha" in fake_docker.containers
    # converged: second call is a no-op
    again = client.post("/api/converge", headers=auth(OPERATE_TOKEN)).json()
    assert again["plan"]["empty"] is True
    # instances endpoint sees it healthy
    (inst,) = client.get("/api/instances", headers=auth(READ_TOKEN)).json()
    assert inst["name"] == "alpha"
    assert inst["healthy"] is True
    # audit recorded the converge
    actions = [row["action"] for row in client.get("/api/audit", headers=auth(READ_TOKEN)).json()]
    assert "converge" in actions


def test_converge_destructive_requires_bound_confirm(
    serving_setup: Settings, fake_docker: FakeDocker
) -> None:
    client = make_client(serving_setup)
    client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    # ad-hoc start of beta -> drift (unwanted) -> destructive plan
    assert client.post("/api/instances/beta/start", headers=auth(OPERATE_TOKEN)).status_code == 200
    first = client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    assert first.status_code == 409
    detail = first.json()["detail"]
    assert detail["confirm_required"] is True
    second = client.post(
        "/api/converge", headers={**auth(OPERATE_TOKEN), "X-Confirm": detail["confirm"]}
    )
    assert second.status_code == 200
    assert {"action": "stop", "profile": "beta", "outcome": "ok"} in second.json()["report"]
    assert "lm-beta" not in fake_docker.containers


@pytest.mark.usefixtures("fake_docker")
def test_pinned_blocks_serving_mutations(serving_setup: Settings) -> None:
    client = make_client(serving_setup)
    resp = client.post(
        "/api/pinned", json={"pinned": True, "reason": "demo"}, headers=auth(ADMIN_TOKEN)
    )
    confirm_token = resp.json()["detail"]["confirm"]
    client.post(
        "/api/pinned",
        json={"pinned": True, "reason": "demo"},
        headers={**auth(ADMIN_TOKEN), "X-Confirm": confirm_token},
    )
    assert client.post("/api/converge", headers=auth(ADMIN_TOKEN)).status_code == 423
    assert client.post("/api/instances/alpha/start", headers=auth(ADMIN_TOKEN)).status_code == 423
    assert client.post("/api/instances/alpha/stop", headers=auth(ADMIN_TOKEN)).status_code == 423


def test_lifecycle_endpoints(serving_setup: Settings, fake_docker: FakeDocker) -> None:
    client = make_client(serving_setup)
    op = auth(OPERATE_TOKEN)
    assert client.post("/api/instances/ghost/start", headers=op).status_code == 404
    assert client.post("/api/instances/broken/start", headers=op).status_code == 422
    assert client.post("/api/instances/beta/start", headers=op).status_code == 200
    assert client.post("/api/instances/ghost/stop", headers=op).status_code == 404
    first = client.post("/api/instances/beta/stop", headers=auth(OPERATE_TOKEN))
    assert first.status_code == 409
    token = first.json()["detail"]["confirm"]
    second = client.post(
        "/api/instances/beta/stop", headers={**auth(OPERATE_TOKEN), "X-Confirm": token}
    )
    assert second.status_code == 200
    assert fake_docker.containers == {}


@pytest.mark.usefixtures("fake_docker")
def test_status_lists_running_instances(serving_setup: Settings) -> None:
    client = make_client(serving_setup)
    client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    body = client.get("/api/status", headers=auth(READ_TOKEN)).json()
    assert body["instances"] == ["alpha"]


@pytest.mark.usefixtures("fake_docker")
def test_services_listed_with_validation(serving_setup: Settings) -> None:
    client = make_client(serving_setup)
    by_name = {s["name"]: s for s in client.get("/api/services", headers=auth(READ_TOKEN)).json()}
    assert by_name["stt"]["image"] == "example/stt:latest"
    assert by_name["stt"]["issues"] == []
    assert any("port" in i for i in by_name["badsvc"]["issues"])


def test_converge_covers_services(serving_setup: Settings, fake_docker: FakeDocker) -> None:
    serving_setup.desired_state_file.write_text(
        "instances:\n  - profile: alpha\n  - profile: stt\n  - profile: badsvc\n"
    )
    client = make_client(serving_setup)
    resp = client.post("/api/converge", headers=auth(OPERATE_TOKEN)).json()
    outcomes = {(r["action"], r["profile"]): r["outcome"] for r in resp["report"]}
    assert outcomes[("start", "alpha")] == "ok"
    assert outcomes[("start", "stt")] == "ok"
    assert {"lm-alpha", "lm-stt"} <= set(fake_docker.containers)
    # invalid service is blocked, not attempted
    assert [b["profile"] for b in resp["plan"]["blocked"]] == ["badsvc"]
    # a service can be stopped like any instance
    first = client.post("/api/instances/stt/stop", headers=auth(OPERATE_TOKEN))
    assert first.status_code == 409
    token = first.json()["detail"]["confirm"]
    second = client.post(
        "/api/instances/stt/stop", headers={**auth(OPERATE_TOKEN), "X-Confirm": token}
    )
    assert second.status_code == 200
    assert "lm-stt" not in fake_docker.containers


# --- engine declaration reaches the catalog ---------------------------


def test_engine_endpoint_reports_default_and_warns_on_a_floating_tag(
    serving_setup: Settings, fake_docker: FakeDocker
) -> None:
    client = make_client(serving_setup)
    assert fake_docker.containers == {}, "nothing running yet — the report must still answer"
    body = client.get("/api/engine", headers=auth(READ_TOKEN)).json()
    assert body["declared_by"] == "settings-default"
    assert any("names no specific build" in w for w in body["warnings"]), (
        "the stock ':server-cuda' default is exactly the floating tag we must flag"
    )


def test_declared_engine_image_overrides_the_default_and_reaches_containers(
    serving_setup: Settings, fake_docker: FakeDocker
) -> None:
    """The wiring test: a declaration that never reaches `docker run` is decoration."""
    pinned_image = "ghcr.io/ggml-org/llama.cpp:server-cuda-b10331"
    serving_setup.desired_state_file.write_text(
        f"engine:\n  image: {pinned_image}\ninstances:\n  - profile: alpha\n"
    )
    client = make_client(serving_setup)

    body = client.get("/api/engine", headers=auth(READ_TOKEN)).json()
    assert body["declared_image"] == pinned_image
    assert body["declared_by"] == "desired-state"
    assert body["warnings"] == [], "a build-pinned tag must not warn"

    client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    run_cmd = next(c for c in fake_docker.calls if c[1] == "run")
    assert pinned_image in run_cmd, "the declared image must be what actually starts"
