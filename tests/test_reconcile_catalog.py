# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""A missing catalogue is not an empty one (requirements §4.1).

A catalogue path pointing at nothing used to read as "nothing is desired", so
the next converge offered to stop every serving container.
"""

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gpudrome import reconcile
from gpudrome.settings import Settings
from tests.conftest import OPERATE_TOKEN, READ_TOKEN, FakeDocker, auth

Break = Callable[[Settings], None]


def _delete_file(settings: Settings) -> None:
    settings.desired_state_file.unlink()


def _delete_catalog(settings: Settings) -> None:
    shutil.rmtree(settings.configs_dir)


def _delete_entries(settings: Settings) -> None:
    """The desired state survives, everything it names is gone."""
    shutil.rmtree(settings.profiles_dir)
    shutil.rmtree(settings.services_dir)


def _write(content: bytes) -> Break:
    def write(settings: Settings) -> None:
        settings.desired_state_file.write_bytes(content)

    return write


BROKEN: dict[str, Break] = {
    "no-desired-state-file": _delete_file,
    "no-catalogue-directory": _delete_catalog,
    "no-profiles-or-services": _delete_entries,
    "empty-file": _write(b""),
    "no-instances-key": _write(b"engine:\n  image: example/llama:server-b1\n"),
    "instances-without-a-list": _write(b"instances:\n"),
    "not-a-mapping": _write(b"- profile: alpha\n"),
    "not-yaml": _write(b"instances: [\n"),
    "not-text": _write(b"\xff\xfe\x00"),
}


@pytest.fixture
def serving(client: TestClient, serving_setup: Settings, fake_docker: FakeDocker) -> FakeDocker:
    """``alpha`` is desired and running."""
    assert reconcile.load_desired(serving_setup.desired_state_file) == ["alpha"]
    started = client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    assert started.json()["converged"] is True
    fake_docker.calls.clear()
    return fake_docker


def _untouched(docker: FakeDocker) -> None:
    assert list(docker.containers) == ["lm-alpha"]
    assert not [c for c in docker.calls if c[1] in ("rm", "run", "stop")]


@pytest.mark.parametrize("broken", BROKEN.values(), ids=BROKEN.keys())
def test_converge_refuses_a_missing_catalogue(
    client: TestClient, serving_setup: Settings, serving: FakeDocker, broken: Break
) -> None:
    broken(serving_setup)

    first = client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    detail = first.json()["detail"]
    # What an operator does with a confirm token is use it: if one is offered,
    # take it, so the assertion below is about containers and not about wording.
    if "confirm" in detail:
        client.post("/api/converge", headers=auth(OPERATE_TOKEN) | {"X-Confirm": detail["confirm"]})

    _untouched(serving)
    assert first.status_code == 409
    assert detail["catalog_missing"] is True
    assert str(serving_setup.configs_dir) in detail["reason"]
    assert "confirm" not in detail
    assert "plan" not in detail


def test_allow_dirty_does_not_override_a_missing_catalogue(
    client: TestClient, serving_setup: Settings, serving: FakeDocker
) -> None:
    serving_setup.desired_state_file.unlink()
    resp = client.post("/api/converge?allow_dirty=true", headers=auth(OPERATE_TOKEN))
    assert resp.status_code == 409
    assert resp.json()["detail"]["catalog_missing"] is True
    _untouched(serving)


def test_the_refusal_is_audited(
    client: TestClient, serving_setup: Settings, serving: FakeDocker
) -> None:
    serving_setup.desired_state_file.unlink()
    client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    newest = client.get("/api/audit", headers=auth(READ_TOKEN)).json()[0]
    assert newest["action"] == "converge"
    assert newest["outcome"] == "refused: catalogue missing"
    _untouched(serving)


@pytest.mark.parametrize("broken", BROKEN.values(), ids=BROKEN.keys())
def test_drift_reports_a_missing_catalogue_instead_of_a_plan(
    client: TestClient, serving_setup: Settings, serving: FakeDocker, broken: Break
) -> None:
    broken(serving_setup)
    resp = client.get("/api/drift", headers=auth(READ_TOKEN))
    assert resp.status_code == 409
    body = resp.json()
    assert body["detail"]["catalog_missing"] is True
    assert not {"stop", "start", "restart", "empty"} & (set(body) | set(body["detail"]))
    _untouched(serving)


def test_an_explicitly_empty_list_still_stops_everything(
    client: TestClient, serving_setup: Settings, serving: FakeDocker
) -> None:
    """The control: "serve nothing" stays expressible, behind the two-step."""
    serving_setup.desired_state_file.write_text("instances: []\n")
    first = client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    detail = first.json()["detail"]
    assert first.status_code == 409
    second = client.post(
        "/api/converge", headers=auth(OPERATE_TOKEN) | {"X-Confirm": detail["confirm"]}
    )
    assert second.json()["plan"]["stop"] == ["alpha"]
    assert not serving.containers


def test_load_desired_names_the_path_and_the_setting(tmp_path: Path) -> None:
    with pytest.raises(reconcile.CatalogMissingError) as caught:
        reconcile.load_desired(tmp_path / "desired-state.yaml")
    assert str(tmp_path / "desired-state.yaml") in str(caught.value)
    assert "CONFIGS_DIR" in str(caught.value)
