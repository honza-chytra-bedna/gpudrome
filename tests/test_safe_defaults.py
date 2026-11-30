# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""What a fresh install gets: loopback binds and a token on the request lane.

Every test here removes the optional deployment module first, so it describes the
code defaults on any installation, including one that overrides them.
"""

import hashlib
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from gpudrome import __main__ as server_main
from gpudrome import profiles, proxy
from gpudrome import settings as settings_module
from gpudrome.settings import Settings, deployment_defaults
from tests.conftest import ADMIN_TOKEN, OPERATE_TOKEN, READ_TOKEN, auth
from tests.test_proxy_http import CHAT, Lane, StubEngine, serve

MAPPED_TOKEN = "synthetic-mapped-token"  # noqa: S105 — test fixture, not a credential


@pytest.fixture(autouse=True)
def fresh_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_module, "deployment_defaults", dict)
    for name in ("HOST", "PROXY_REQUIRE_TOKEN", "ENGINE_BIND_HOST", "CLI_URL"):
        monkeypatch.delenv(f"GPUDROME_{name}", raising=False)


def test_the_code_defaults_are_the_safe_ones() -> None:
    st = Settings()
    assert st.host == "127.0.0.1"
    assert st.proxy_require_token is True
    assert st.engine_bind_host == "127.0.0.1"
    assert st.cli_url == "http://127.0.0.1:8100"


def test_the_environment_can_open_each_of_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPUDROME_HOST", "192.0.2.10")
    monkeypatch.setenv("GPUDROME_PROXY_REQUIRE_TOKEN", "false")
    monkeypatch.setenv("GPUDROME_ENGINE_BIND_HOST", "")
    st = Settings()
    assert (st.host, st.proxy_require_token, st.engine_bind_host) == ("192.0.2.10", False, None)


# -- the optional deployment module ------------------------------------------


def _plant(monkeypatch: pytest.MonkeyPatch, defaults: dict[str, Any]) -> None:
    module = types.ModuleType("planted_deployment")
    module.__dict__["DEFAULTS"] = defaults
    monkeypatch.setitem(sys.modules, "planted_deployment", module)
    monkeypatch.setattr(settings_module, "_DEPLOYMENT_MODULE", "planted_deployment")


def test_a_deployment_module_overrides_below_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()  # the real loader, pointed at a planted module
    monkeypatch.delenv("GPUDROME_HOST", raising=False)
    _plant(monkeypatch, {"host": "192.0.2.1", "port": 9000})
    assert (Settings().host, Settings().port) == ("192.0.2.1", 9000)
    monkeypatch.setenv("GPUDROME_HOST", "192.0.2.2")
    assert Settings().host == "192.0.2.2"
    assert Settings(host="192.0.2.3").host == "192.0.2.3"


def test_a_misspelt_deployment_key_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    _plant(monkeypatch, {"hots": "192.0.2.1"})
    with pytest.raises(ValueError, match="hots"):
        deployment_defaults()


def test_a_broken_import_inside_the_module_is_not_read_as_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.undo()
    (tmp_path / "broken_deployment.py").write_text("import not_installed_anywhere\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(settings_module, "_DEPLOYMENT_MODULE", "broken_deployment")
    with pytest.raises(ModuleNotFoundError, match="not_installed_anywhere"):
        deployment_defaults()


def test_no_module_means_no_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    monkeypatch.setattr(settings_module, "_DEPLOYMENT_MODULE", "gpudrome.not_there")
    assert deployment_defaults() == {}


# -- binds ---------------------------------------------------------------------


def test_the_proxy_binds_loopback(monkeypatch: pytest.MonkeyPatch, data_root: Path) -> None:
    monkeypatch.setenv("GPUDROME_DATA_ROOT", str(data_root))
    seen: list[uvicorn.Config] = []
    monkeypatch.setattr(uvicorn.Server, "run", lambda self: seen.append(self.config))
    proxy.main([])
    assert (seen[0].host, seen[0].port) == ("127.0.0.1", 8101)


def test_the_server_entry_point_binds_what_settings_say(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    server_main.main()
    assert seen == {"app": "gpudrome.app:app", "host": "127.0.0.1", "port": 8100}


def test_a_profile_naming_no_host_is_bound_to_loopback() -> None:
    bare = profiles.ProfileInfo(name="a", args=profiles.parse_args("-m /models/a.gguf\n"))
    spec = bare.to_spec("/models", "img", Settings().engine_bind_host)
    assert spec.argv == ("-m", "/models/a.gguf", "--host", "127.0.0.1")
    named = profiles.ProfileInfo(name="b", args=profiles.parse_args("--host 192.0.2.5\n"))
    assert named.to_spec("/models", "img", "127.0.0.1").argv == ("--host", "192.0.2.5")


def test_the_catalog_the_api_serves_carries_the_bind(serving_setup: Settings) -> None:
    from gpudrome.api import _catalog  # noqa: PLC0415 — the one private seam under test

    spec = _catalog(serving_setup)["alpha"].spec
    assert spec is not None
    assert spec.argv[-2:] == ("--host", "127.0.0.1")


# -- the request lane takes a token -------------------------------------------


@pytest.fixture
def closed(settings: Settings) -> Iterator[Lane]:
    """The lane exactly as a fresh install builds it."""
    engine = StubEngine()
    stub = uvicorn.Config(
        engine,
        access_log=False,
        server_header=False,
        date_header=False,
        lifespan="off",
        log_config=None,
    )
    with serve(stub) as engine_url:
        rig = Lane(settings, engine, engine_url)
        mapped = hashlib.sha256(MAPPED_TOKEN.encode()).hexdigest()
        rig.configure(tokens={mapped: "interactive"})
        rig.proxy = proxy.create_proxy(Settings(data_root=settings.data_root))
        with serve(proxy.server_config(rig.proxy, "127.0.0.1", 0)) as url:
            rig.url = url
            try:
                yield rig
            finally:
                engine.release_all()
                rig.pool.shutdown(wait=True, cancel_futures=True)


def _call(lane: Lane, method: str, path: str, token: str | None) -> httpx.Response:
    headers = {"x-stub-id": "probe", **(auth(token) if token else {})}
    with httpx.Client(timeout=10, trust_env=False) as client:
        return client.request(method, lane.url + path, headers=headers, content=b"{}")


ENGINE_PATHS = [
    ("POST", CHAT),
    ("POST", "/v1/embeddings"),
    ("POST", "/tokenize"),
    ("GET", "/v1/models"),
    ("GET", "/props"),
    ("GET", "/metrics"),
]


@pytest.mark.parametrize(("method", "path"), ENGINE_PATHS)
@pytest.mark.parametrize(
    ("token", "status"), [(None, 401), ("wrong", 403), (READ_TOKEN, 403)], ids=["none", "bad", "ro"]
)
def test_no_token_no_engine(
    closed: Lane, method: str, path: str, token: str | None, status: int
) -> None:
    assert _call(closed, method, path, token).status_code == status
    assert "probe" not in closed.engine.arrived


@pytest.mark.parametrize(
    "token", [MAPPED_TOKEN, OPERATE_TOKEN, ADMIN_TOKEN], ids=["mapped", "operate", "admin"]
)
def test_a_known_token_gets_through_and_stops_at_the_proxy(closed: Lane, token: str) -> None:
    assert _call(closed, "POST", CHAT, token).status_code == 200
    names = {k.lower() for k, _ in closed.engine.requests["probe"]["headers"]}
    assert b"authorization" not in names


def test_a_jobs_token_may_use_the_engine(closed: Lane) -> None:
    path = closed.settings.tokens_file
    entries = json.loads(path.read_text())
    digest = hashlib.sha256(b"synthetic-jobs").hexdigest()
    entries.append({"name": "proj", "token_sha256": digest, "scopes": ["jobs"]})
    path.write_text(json.dumps(entries))
    assert _call(closed, "POST", CHAT, "synthetic-jobs").status_code == 200


def test_health_stays_open_and_metrics_keep_their_own_rule(closed: Lane) -> None:
    for path in ("/health", "/v1/health", "/dispatch/health"):
        assert _call(closed, "GET", path, None).status_code == 200
    assert _call(closed, "GET", "/dispatch/metrics", None).status_code == 401
    assert _call(closed, "GET", "/dispatch/metrics", READ_TOKEN).status_code == 200
    # Only the probe itself is open, not the path under another verb.
    assert _call(closed, "POST", "/health", None).status_code == 401
