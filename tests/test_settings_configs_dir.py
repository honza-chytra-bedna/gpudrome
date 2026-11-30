# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Where the catalog checkout is: a setting, not a computed path (§4.1)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gpudrome.app import create_app
from gpudrome.settings import Settings
from tests.conftest import READ_TOKEN, FakeDocker, auth

VARIABLE = "GPUDROME_CONFIGS_DIR"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VARIABLE, raising=False)


def test_the_default_follows_the_data_root(tmp_path: Path) -> None:
    settings = Settings(data_root=tmp_path)
    assert settings.configs_dir == tmp_path / "registry" / "gpudrome-config"
    assert settings.desired_state_file == settings.configs_dir / "ml-server" / "desired-state.yaml"


def test_the_environment_moves_the_whole_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VARIABLE, str(tmp_path / "elsewhere"))
    settings = Settings(data_root=tmp_path / "data")
    base = tmp_path / "elsewhere" / "ml-server"
    assert settings.profiles_dir == base / "profiles"
    assert settings.services_dir == base / "services"
    assert settings.desired_state_file == base / "desired-state.yaml"


def test_an_empty_variable_means_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VARIABLE, "")
    settings = Settings(data_root=tmp_path)
    assert settings.configs_dir == tmp_path / "registry" / "gpudrome-config"


def test_a_home_relative_path_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(VARIABLE, "~/catalog")
    assert Settings().configs_dir == tmp_path / "catalog"


def test_the_api_reads_the_configured_catalog(
    data_root: Path, tmp_path: Path, fake_docker: FakeDocker
) -> None:
    ml = tmp_path / "catalog" / "ml-server"
    (ml / "services").mkdir(parents=True)
    (ml / "services" / "elsewhere.yaml").write_text("image: example/stt:latest\nport: 9200\n")
    (ml / "desired-state.yaml").write_text("instances:\n  - profile: elsewhere\n")
    client = TestClient(create_app(Settings(data_root=data_root, configs_dir=tmp_path / "catalog")))
    body = client.get("/api/drift", headers=auth(READ_TOKEN)).json()
    assert body["desired"] == ["elsewhere"]
    assert not fake_docker.containers
