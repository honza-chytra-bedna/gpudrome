# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Batch jobs: one-shot services, ``run``/``logs``, the GPU preflight, and spike
file staging. Each test pins one behaviour a lane depends on."""

import hashlib
import json
import os
import shutil
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from gpudrome import api, audit, cli, engine, reconcile, services, spikes, telemetry
from gpudrome.app import create_app
from gpudrome.settings import Settings
from tests.conftest import ADMIN_TOKEN, OPERATE_TOKEN, READ_TOKEN, FakeDocker, auth

ONE_SHOT = 'image: example/batch:1\nport: 8899\nhealth_path: null\nrestart: "no"\n'
WRONG_TOKEN = "not-a-token"  # noqa: S105 — test fixture
GPU_CARD = {"name": "3090", "memory_total_mib": 24576, "memory_used_mib": 0}


@pytest.fixture
def batch(
    serving_setup: Settings,
    fake_docker: FakeDocker,  # noqa: ARG001 — requested for its patching of docker
) -> TestClient:
    """alpha/beta/stt as in serving_setup, plus a one-shot `job` and a GPU one-shot `gpujob`."""
    (serving_setup.services_dir / "job.yaml").write_text(ONE_SHOT + "gpu: false\n")
    (serving_setup.services_dir / "gpujob.yaml").write_text(ONE_SHOT + "vram_gb: 10\n")
    return TestClient(create_app(serving_setup))


def ops() -> dict[str, str]:
    return auth(OPERATE_TOKEN)


def audit_rows(settings: Settings, prefix: str) -> list[dict[str, Any]]:
    return [r for r in audit.tail(settings.audit_db, limit=100) if r["action"].startswith(prefix)]


def gpu(monkeypatch: pytest.MonkeyPatch, used_mib: int) -> None:
    card = {**GPU_CARD, "memory_used_mib": used_mib}
    monkeypatch.setattr(telemetry, "gpu", lambda: [card])


# --- 1. one-shot services ----------------------------------------------------


def test_default_spec_sha_is_what_it_was_before_restart_existed() -> None:
    """Adding the field must not re-identify every running container: the sha is
    compared against the one stamped on it at start, and a change reads as
    `restart` drift across the whole box."""
    spec = engine.ServiceSpec(name="x", image="img", argv=("a",), port=9)
    legacy = {
        "name": "x", "image": "img", "argv": ["a"], "port": 9, "health_path": "/health",
        "volumes": [], "env": [], "env_file": None, "gpu": True,
    }  # fmt: skip
    expected = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()[:16]
    assert spec.sha() == expected


def test_restart_changes_the_sha_but_vram_hint_does_not() -> None:
    base = engine.ServiceSpec(name="x", image="img")
    assert engine.ServiceSpec(name="x", image="img", restart="no").sha() != base.sha()
    assert engine.ServiceSpec(name="x", image="img", vram_gb=12).sha() == base.sha()


def test_service_yaml_restart_no_quoted_and_bare(tmp_path: Path) -> None:
    (tmp_path / "quoted.yaml").write_text('image: i\nport: 1\nrestart: "no"\n')
    (tmp_path / "bare.yaml").write_text("image: i\nport: 1\nrestart: no\n")  # YAML 1.1: False
    (tmp_path / "plain.yaml").write_text("image: i\nport: 1\n")
    got = {s.name: s for s in services.load_services(tmp_path)}
    assert got["quoted"].spec is not None
    assert got["quoted"].spec.restart == "no"
    assert got["bare"].spec is not None
    assert got["bare"].spec.restart == "no"
    assert got["plain"].spec is not None
    assert got["plain"].spec.restart == "unless-stopped"


def test_service_yaml_rejects_bad_restart_and_vram(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("image: i\nport: 1\nrestart: sometimes\n")
    (tmp_path / "b.yaml").write_text("image: i\nport: 1\nvram_gb: -3\n")
    for info in services.load_services(tmp_path):
        assert info.spec is None
        assert info.issues


def test_start_passes_the_restart_policy_and_run_env_last(fake_docker: FakeDocker) -> None:
    default = engine.ServiceSpec(name="svc", image="i", env=(("A", "spec"),))
    oneshot = engine.ServiceSpec(name="job", image="i", restart="no")
    engine.start(default)
    engine.start(oneshot, extra_env=(("A", "run"),))
    runs = [c for c in fake_docker.calls if c[1] == "run"]
    assert runs[0][runs[0].index("--restart") + 1] == "unless-stopped"
    assert runs[1][runs[1].index("--restart") + 1] == "no"
    assert "lm.restart=no" in runs[1]
    assert "A=run" in runs[1]


def test_extra_env_comes_after_spec_env_so_docker_lets_it_win(fake_docker: FakeDocker) -> None:
    spec = engine.ServiceSpec(name="job", image="i", restart="no", env=(("A", "spec"),))
    engine.start(spec, extra_env=(("A", "run"),))
    (call,) = [c for c in fake_docker.calls if c[1] == "run"]
    assert call.index("A=spec") < call.index("A=run")


def test_exited_one_shot_reports_exit_code_and_times(
    batch: TestClient, fake_docker: FakeDocker
) -> None:
    assert batch.post("/api/instances/job/run", headers=ops()).status_code == 200
    fake_docker.finish("lm-job", 3)
    (row,) = batch.get("/api/instances", headers=auth(READ_TOKEN)).json()
    assert (row["state"], row["exit_code"], row["one_shot"]) == ("exited", 3, True)
    assert row["started_at"]
    assert row["finished_at"]
    one = batch.get("/api/instances/job", headers=auth(READ_TOKEN)).json()
    assert one["exit_code"] == 3
    assert batch.get("/api/instances/ghost", headers=auth(READ_TOKEN)).status_code == 404


def test_running_instance_has_no_exit_code(batch: TestClient) -> None:
    batch.post("/api/instances/job/run", headers=ops())
    row = batch.get("/api/instances/job", headers=auth(READ_TOKEN)).json()
    assert row["state"] == "running"
    assert row["exit_code"] is None
    assert row["finished_at"] is None


def _inst(spec: engine.ServiceSpec, state: str, restart: str | None) -> engine.Instance:
    return engine.Instance(
        name=spec.name, container_id="c", state=state, status="x", spec_sha=spec.sha(),
        port=spec.port, health_path=None, restart=restart,
    )  # fmt: skip


def test_drift_ignores_an_exited_adhoc_one_shot() -> None:
    spec = engine.ServiceSpec(name="job", image="i", restart="no")
    plan = reconcile.plan([], {}, [_inst(spec, "exited", "no")])
    assert plan.empty
    assert plan.stop == []


def test_drift_still_stops_an_exited_ordinary_service_and_a_running_one_shot() -> None:
    svc = engine.ServiceSpec(name="svc", image="i")
    job = engine.ServiceSpec(name="job", image="i", restart="no")
    plan = reconcile.plan(
        [], {}, [_inst(svc, "exited", "unless-stopped"), _inst(job, "running", "no")]
    )
    assert plan.stop == ["job", "svc"]


def test_desired_exited_one_shot_is_not_restarted_but_a_service_is() -> None:
    job = engine.ServiceSpec(name="job", image="i", restart="no", port=1)
    svc = engine.ServiceSpec(name="svc", image="i", port=2)
    cat = {
        n: reconcile.Entry(name=n, kind="service", spec=s, issues=[])
        for n, s in (("job", job), ("svc", svc))
    }
    plan = reconcile.plan(
        ["job", "svc"], cat, [_inst(job, "exited", "no"), _inst(svc, "exited", "unless-stopped")]
    )
    assert plan.restart == ["svc"]


def test_stop_of_an_exited_one_shot_needs_no_confirm_and_reports_the_code(
    batch: TestClient, fake_docker: FakeDocker
) -> None:
    batch.post("/api/instances/job/run", headers=ops())
    # Running: still the two-step.
    assert batch.post("/api/instances/job/stop", headers=ops()).status_code == 409
    fake_docker.finish("lm-job", 7)
    done = batch.post("/api/instances/job/stop", headers=ops())
    assert done.status_code == 200
    assert done.json() == {"profile": "job", "stopped": True, "was": "exited", "exit_code": 7}
    assert fake_docker.containers == {}


def test_converge_leaves_an_exited_adhoc_one_shot_alone(
    batch: TestClient, fake_docker: FakeDocker
) -> None:
    batch.post("/api/instances/alpha/start", headers=ops())
    batch.post("/api/instances/job/run", headers=ops())
    fake_docker.finish("lm-job", 0)
    drift = batch.get("/api/drift", headers=auth(READ_TOKEN)).json()
    assert drift["empty"] is True
    assert "lm-job" in fake_docker.containers  # converge did not remove it either


# --- 2. run / logs -----------------------------------------------------------


def test_run_starts_a_one_shot_with_env_and_audits_keys_not_values(
    batch: TestClient, serving_setup: Settings, fake_docker: FakeDocker
) -> None:
    resp = batch.post(
        "/api/instances/job/run", json={"env": {"SPIKE": "s-current", "T": "sekret"}}, headers=ops()
    )
    assert resp.status_code == 200
    (call,) = [c for c in fake_docker.calls if c[1] == "run"]
    assert "SPIKE=s-current" in call
    assert call[call.index("--restart") + 1] == "no"
    (row,) = audit_rows(serving_setup, "run:job")
    assert row["outcome"] == "ok"
    assert "sekret" not in json.dumps(row)
    assert "SPIKE" in json.dumps(row)  # the key is recorded


def test_run_refuses_a_service_that_is_not_a_one_shot(batch: TestClient) -> None:
    assert batch.post("/api/instances/stt/run", headers=ops()).status_code == 422
    assert batch.post("/api/instances/alpha/run", headers=ops()).status_code == 422
    assert batch.post("/api/instances/nope/run", headers=ops()).status_code == 404


def test_run_needs_operate_scope(batch: TestClient) -> None:
    assert batch.post("/api/instances/job/run", headers=auth(READ_TOKEN)).status_code == 403
    assert batch.post("/api/instances/job/run").status_code == 401


def test_run_refuses_while_pinned(batch: TestClient, fake_docker: FakeDocker) -> None:
    first = batch.post(
        "/api/pinned", json={"pinned": True, "reason": "demo"}, headers=auth(ADMIN_TOKEN)
    )
    batch.post(
        "/api/pinned", json={"pinned": True, "reason": "demo"},
        headers={**auth(ADMIN_TOKEN), "X-Confirm": first.json()["detail"]["confirm"]},
    )  # fmt: skip
    assert batch.post("/api/instances/job/run", headers=ops()).status_code == 423
    assert [c for c in fake_docker.calls if c[1] == "run"] == []


def test_run_refuses_a_second_run_while_one_is_in_flight(batch: TestClient) -> None:
    assert batch.post("/api/instances/job/run", headers=ops()).status_code == 200
    again = batch.post("/api/instances/job/run", headers=ops())
    assert again.status_code == 409
    assert again.json()["detail"] == {"already_running": "job"}


def test_run_again_clears_the_previous_runs_leftover(
    batch: TestClient, fake_docker: FakeDocker
) -> None:
    batch.post("/api/instances/job/run", headers=ops())
    fake_docker.finish("lm-job", 1)
    assert batch.post("/api/instances/job/run", headers=ops()).status_code == 200
    assert fake_docker.containers["lm-job"]["state"] == "running"


@pytest.mark.parametrize(
    "env", [{"1BAD": "x"}, {"A B": "x"}, {"K": "x" * 5000}, {f"K{i}": "v" for i in range(40)}]
)
def test_run_rejects_a_bad_env(batch: TestClient, env: dict[str, str]) -> None:
    assert batch.post("/api/instances/job/run", json={"env": env}, headers=ops()).status_code == 422


def test_logs_tail_through_the_api(batch: TestClient, fake_docker: FakeDocker) -> None:
    batch.post("/api/instances/job/run", headers=ops())
    fake_docker.logs["lm-job"] = "\n".join(f"line {i}" for i in range(10))
    got = batch.get("/api/instances/job/logs?tail=3", headers=auth(READ_TOKEN)).json()
    assert got["logs"] == "line 7\nline 8\nline 9\n"
    assert got["truncated"] is False
    assert batch.get("/api/instances/ghost/logs", headers=auth(READ_TOKEN)).status_code == 404
    assert batch.get("/api/instances/job/logs").status_code == 401


def test_logs_are_capped(
    batch: TestClient, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "MAX_LOG_BYTES", 20)
    batch.post("/api/instances/job/run", headers=ops())
    fake_docker.logs["lm-job"] = "x" * 100
    got = batch.get("/api/instances/job/logs", headers=auth(READ_TOKEN)).json()
    assert got["truncated"] is True
    assert len(got["logs"]) == 20


# --- 3. GPU preflight --------------------------------------------------------


def test_preflight_refuses_and_names_the_serving_profile(
    batch: TestClient,
    serving_setup: Settings,
    fake_docker: FakeDocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch.post("/api/instances/alpha/start", headers=ops())  # a GPU serving profile
    gpu(monkeypatch, used_mib=20000)  # 4.5 GB free, job wants 10
    resp = batch.post("/api/instances/gpujob/run", headers=ops())
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["gpu_preflight_failed"]
    assert detail["gpu_holders"] == ["alpha"]
    assert "gdr stop alpha" in detail["message"]
    assert "10 GB" in detail["message"]
    assert "lm-gpujob" not in fake_docker.containers  # nothing started
    assert "lm-alpha" in fake_docker.containers  # and nothing was stopped
    (row,) = audit_rows(serving_setup, "run:gpujob")
    assert row["outcome"].startswith("refused")


def test_preflight_passes_when_it_fits(batch: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu(monkeypatch, used_mib=1000)
    assert batch.post("/api/instances/gpujob/run", headers=ops()).status_code == 200


def test_preflight_skips_specs_without_a_declared_need_or_a_gpu(
    batch: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    gpu(monkeypatch, used_mib=24000)  # full
    assert batch.post("/api/instances/job/run", headers=ops()).status_code == 200  # gpu: false
    assert batch.post("/api/instances/alpha/start", headers=ops()).status_code == 200  # no vram_gb


def test_preflight_also_guards_plain_start(
    batch: TestClient, serving_setup: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    (serving_setup.services_dir / "big.yaml").write_text("image: i\nport: 1\nvram_gb: 30\n")
    gpu(monkeypatch, used_mib=0)
    assert batch.post("/api/instances/big/start", headers=ops()).status_code == 409


def test_preflight_unreadable_gpu_does_not_block(
    batch: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(telemetry, "gpu", lambda: None)
    assert batch.post("/api/instances/gpujob/run", headers=ops()).status_code == 200


# --- 4. spike staging --------------------------------------------------------


def put(c: TestClient, spike: str, path: str, data: bytes, token: str = OPERATE_TOKEN) -> Any:
    return c.put(
        f"/api/spikes/{spike}/file", params={"path": path}, content=data, headers=auth(token)
    )


def test_put_get_ls_round_trip_with_sha256_and_audit(
    batch: TestClient, serving_setup: Settings
) -> None:
    data = os.urandom(5000)
    digest = hashlib.sha256(data).hexdigest()
    resp = put(batch, "s-current", "in/ortho.bin", data)
    assert resp.status_code == 200
    assert resp.json()["sha256"] == digest
    assert resp.json()["size_bytes"] == 5000
    assert (serving_setup.spikes_dir / "s-current/in/ortho.bin").read_bytes() == data
    got = batch.get("/api/spikes/s-current/file", params={"path": "in/ortho.bin"}, headers=ops())
    assert got.content == data
    assert got.headers["X-Content-SHA256"] == digest
    listing = batch.get("/api/spikes/s-current/files", headers=ops()).json()
    assert [(f["path"], f["size_bytes"]) for f in listing["files"]] == [("in/ortho.bin", 5000)]
    sub = batch.get("/api/spikes/s-current/files", params={"path": "in"}, headers=ops()).json()
    assert len(sub["files"]) == 1
    for prefix in ("spike-put:", "spike-get:"):
        (row,) = audit_rows(serving_setup, prefix)
        assert row["outcome"] == "ok"
        assert digest in json.dumps(row)


def test_put_replaces_atomically_and_says_so(batch: TestClient, serving_setup: Settings) -> None:
    put(batch, "s", "f.txt", b"one")
    again = put(batch, "s", "f.txt", b"two!")
    assert again.json()["replaced"] is True
    assert (serving_setup.spikes_dir / "s/f.txt").read_bytes() == b"two!"
    assert not list((serving_setup.spikes_dir / "s").glob("*.lm-part"))


@pytest.mark.parametrize(
    "path", ["../x", "a/../../x", "/etc/passwd", "a//b", "./a", "a/.", "a\\b", "", "a/\0b"]
)
def test_put_and_get_reject_paths_that_leave_the_spike(
    batch: TestClient, serving_setup: Settings, path: str
) -> None:
    assert put(batch, "s", path, b"x").status_code == 422
    assert batch.get("/api/spikes/s/file", params={"path": path}, headers=ops()).status_code in (
        404,
        422,
    )
    assert not (serving_setup.spikes_dir.parent / "x").exists()


@pytest.mark.parametrize("spike", ["..", ".", "a..b/c", ".hidden", "-x", "a b", "x" * 80])
def test_bad_spike_names_are_refused(batch: TestClient, spike: str) -> None:
    resp = batch.put(
        "/api/spikes/" + spike.replace("/", "%2F") + "/file",
        params={"path": "f"},
        content=b"x",
        headers=ops(),
    )
    assert resp.status_code in (404, 422)


def test_a_symlinked_directory_is_never_followed(
    batch: TestClient, serving_setup: Settings, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("nope")
    put(batch, "s", "seed", b"x")
    (serving_setup.spikes_dir / "s" / "link").symlink_to(outside, target_is_directory=True)
    assert put(batch, "s", "link/new", b"x").status_code == 422
    assert not (outside / "new").exists()
    assert (
        batch.get("/api/spikes/s/file", params={"path": "link/secret"}, headers=ops()).status_code
        == 422
    )
    listing = batch.get("/api/spikes/s/files", headers=ops()).json()["files"]
    assert [f["path"] for f in listing] == ["seed"]  # the link and what it points at: invisible


def test_a_symlinked_file_is_never_followed(
    batch: TestClient, serving_setup: Settings, tmp_path: Path
) -> None:
    victim = tmp_path / "victim"
    victim.write_text("keep")
    put(batch, "s", "seed", b"x")
    (serving_setup.spikes_dir / "s" / "f").symlink_to(victim)
    assert put(batch, "s", "f", b"clobber").status_code == 422
    assert victim.read_text() == "keep"
    assert batch.get("/api/spikes/s/file", params={"path": "f"}, headers=ops()).status_code == 422


def test_a_symlinked_spike_dir_is_refused(
    batch: TestClient, serving_setup: Settings, tmp_path: Path
) -> None:
    serving_setup.spikes_dir.mkdir(parents=True, exist_ok=True)
    (serving_setup.spikes_dir / "evil").symlink_to(tmp_path, target_is_directory=True)
    assert put(batch, "evil", "f", b"x").status_code == 422
    assert not (tmp_path / "f").exists()


def test_put_enforces_the_size_cap(batch: TestClient, serving_setup: Settings) -> None:
    serving_setup.spike_max_file_bytes = 10
    assert put(batch, "s", "big", b"x" * 11).status_code == 413
    assert put(batch, "s", "ok", b"x" * 10).status_code == 200
    assert not (serving_setup.spikes_dir / "s/big").exists()
    (row,) = audit_rows(serving_setup, "spike-put:s/big")
    assert row["outcome"].startswith("refused")


def test_put_checks_disk_headroom_before_writing(
    batch: TestClient, serving_setup: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(1000, 0, 105))
    assert put(batch, "s", "f", b"x" * 100).status_code == 507  # 100 x 1.2 > 105
    assert not (serving_setup.spikes_dir / "s/f").exists()
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(1000, 0, 125))
    assert put(batch, "s", "f", b"x" * 100).status_code == 200


def test_put_requires_content_length(batch: TestClient) -> None:
    def body() -> Any:
        yield b"abc"  # a generator body goes out chunked, with no Content-Length

    resp = batch.put("/api/spikes/s/file", params={"path": "f"}, content=body(), headers=ops())
    assert resp.status_code == 411


def test_staging_scopes_and_pin(batch: TestClient) -> None:
    assert put(batch, "s", "f", b"x", token=READ_TOKEN).status_code == 403  # read is not enough
    assert batch.get("/api/spikes/s/files", headers=auth(READ_TOKEN)).status_code == 403
    assert (
        batch.get("/api/spikes/s/file", params={"path": "f"}, headers=auth(READ_TOKEN)).status_code
        == 403
    )
    assert put(batch, "s", "f", b"x", token=WRONG_TOKEN).status_code == 403


def test_ls_and_get_of_a_missing_spike_or_file_are_404(batch: TestClient) -> None:
    assert batch.get("/api/spikes/nope/files", headers=ops()).status_code == 404
    put(batch, "s", "f", b"x")
    assert batch.get("/api/spikes/s/file", params={"path": "g"}, headers=ops()).status_code == 404


def test_resolver_unit(tmp_path: Path) -> None:
    root = tmp_path / "s"
    root.mkdir()
    assert spikes.resolve(root, "a/b.txt") == root / "a/b.txt"
    for bad in ("..", "a/..", "/abs", "a//b", "a/./b"):
        with pytest.raises(spikes.SpikePathError):
            spikes.resolve(root, bad)


# --- CLI, end to end through the real API ------------------------------------


class _Borrowed:
    """The CLI uses its client as a context manager and so closes it; the one
    TestClient these tests share must outlive each command."""

    def __init__(self, client: TestClient) -> None:
        self._client = client

    def __enter__(self) -> TestClient:
        return self._client

    def __exit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def lm(batch: TestClient, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    batch.headers.update(ops())
    monkeypatch.setattr(cli, "_client", lambda: _Borrowed(batch))
    # A stand-in for the module, not a patch of it: `time.monotonic` is shared
    # with the event loop under TestClient, and replacing it there hangs the suite.
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setattr(cli, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: clock.now))
    return batch


@pytest.mark.usefixtures("lm")
def test_cli_put_get_ls_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "ortho.tif"
    src.write_bytes(os.urandom(3000))
    assert cli.main(["put", str(src), "s-current/in/"]) == 0  # trailing slash keeps the name
    assert cli.main(["put", str(src), "s-current/in/renamed.tif"]) == 0
    assert cli.main(["ls", "s-current"]) == 0
    out = capsys.readouterr().out
    assert "in/ortho.tif" in out
    assert "in/renamed.tif" in out
    dest = tmp_path / "back.tif"
    assert cli.main(["get", "s-current/in/renamed.tif", str(dest)]) == 0
    assert dest.read_bytes() == src.read_bytes()
    assert cli.main(["get", "s-current/in/nope", str(tmp_path / "x")]) == 1


@pytest.mark.usefixtures("lm")
def test_cli_get_discards_a_download_that_fails_its_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "f"
    src.write_bytes(b"data")
    cli.main(["put", str(src), "s/f"])
    monkeypatch.setattr(cli, "_sha256", lambda _p: "0" * 64)
    dest = tmp_path / "out"
    assert cli.main(["get", "s/f", str(dest)]) == 1
    assert not dest.exists()
    assert not (tmp_path / "out.part").exists()


def test_cli_run_wait_returns_the_containers_exit_code(
    lm: TestClient, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_get = lm.get

    def finishing_get(url: str, *a: Any, **kw: Any) -> Any:
        fake_docker.finish("lm-job", 5)  # the job ends while the CLI polls
        return real_get(url, *a, **kw)

    monkeypatch.setattr(lm, "get", finishing_get)
    assert cli.main(["run", "job", "--wait", "--env", "SPIKE=s-current"]) == 5


@pytest.mark.usefixtures("lm")
def test_cli_run_without_wait_returns_at_once(fake_docker: FakeDocker) -> None:
    assert cli.main(["run", "job"]) == 0
    assert fake_docker.containers["lm-job"]["state"] == "running"


@pytest.mark.usefixtures("lm")
def test_cli_run_timeout_stops_waiting_but_not_the_job(fake_docker: FakeDocker) -> None:
    assert cli.main(["run", "job", "--wait", "--timeout", "10"]) == cli.EXIT_TIMEOUT
    assert fake_docker.containers["lm-job"]["state"] == "running"


@pytest.mark.usefixtures("lm")
def test_cli_run_refusal_is_a_nonzero_exit() -> None:
    assert cli.main(["run", "stt"]) == 1
    assert cli.main(["run", "job", "--env", "NOEQUALS"]) == 2


@pytest.mark.usefixtures("lm")
def test_cli_logs_prints_the_tail(
    fake_docker: FakeDocker, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["run", "job"])
    fake_docker.logs["lm-job"] = "a\nb\nc"
    capsys.readouterr()
    assert cli.main(["logs", "job", "--tail", "2"]) == 0
    assert capsys.readouterr().out == "b\nc\n"


def test_a_symlink_to_a_file_inside_the_same_spike_is_also_refused(
    batch: TestClient, serving_setup: Settings
) -> None:
    """Confinement is "no links", not "links that stay inside": the
    is-it-under-the-root check would let this one through."""
    put(batch, "s", "real.txt", b"data")
    (serving_setup.spikes_dir / "s" / "alias.txt").symlink_to("real.txt")
    assert (
        batch.get("/api/spikes/s/file", params={"path": "alias.txt"}, headers=ops()).status_code
        == 422
    )
    assert put(batch, "s", "alias.txt", b"x").status_code == 422
    assert (serving_setup.spikes_dir / "s" / "real.txt").read_bytes() == b"data"
    listed = batch.get("/api/spikes/s/files", headers=ops()).json()["files"]
    assert [f["path"] for f in listed] == ["real.txt"]


def test_the_writer_will_not_open_through_a_planted_symlink(tmp_path: Path) -> None:
    """The O_NOFOLLOW layer, alone: a link swapped in after the path check."""
    victim = tmp_path / "victim"
    victim.write_text("keep")
    target = tmp_path / "f"
    (tmp_path / "f.lm-part").symlink_to(victim)
    with pytest.raises(OSError, match=r"symbolic|Too many"):
        spikes.AtomicWriter(target, max_bytes=100)
    assert victim.read_text() == "keep"


def test_the_writer_enforces_its_cap_as_bytes_arrive(tmp_path: Path) -> None:
    writer = spikes.AtomicWriter(tmp_path / "f", max_bytes=5)
    writer.write(b"abc")
    with pytest.raises(spikes.SpikePathError):
        writer.write(b"def")
    writer.abort()
    assert list(tmp_path.iterdir()) == []


def test_an_oversized_put_is_refused_before_anything_is_created(
    batch: TestClient, serving_setup: Settings
) -> None:
    serving_setup.spike_max_file_bytes = 10
    assert put(batch, "fresh", "big", b"x" * 11).status_code == 413
    assert not (serving_setup.spikes_dir / "fresh").exists()
