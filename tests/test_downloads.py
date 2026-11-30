# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Model downloads: the staging→verify→promote discipline, the job record, and
the API surface (scopes, pinned mode, the delete two-step).

Nothing here touches the network: the HF seam is monkeypatched at the three
functions that would, exactly as ``FakeDocker`` stands in for the docker CLI.
"""

import hashlib
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from fastapi.testclient import TestClient

from gpudrome import hf, jobs, registry
from gpudrome.app import create_app
from gpudrome.settings import Settings
from tests.conftest import OPERATE_TOKEN, READ_TOKEN, auth

PAYLOAD = b"GGUF" + b"x" * 1020
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()
REPO = "unsloth/Demo-GGUF"
FILENAME = "demo-Q8_0.gguf"


def fake_files(payload: bytes = PAYLOAD, sha: str | None = PAYLOAD_SHA) -> list[dict[str, Any]]:
    return [
        {"filename": FILENAME, "size_bytes": len(payload), "sha256": sha},
        {"filename": "nested/shard-Q4.gguf", "size_bytes": len(payload), "sha256": sha},
    ]


@pytest.fixture
def hf_stub(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stand-in for the HF seam. ``state`` lets a test swap the payload."""
    state: dict[str, Any] = {"payload": PAYLOAD, "files": fake_files(), "chunks": 4}

    def _repo_files(
        repo: str, *, token: str | None = None, suffixes: tuple[str, ...] = (".gguf",)
    ) -> list[dict[str, Any]]:
        state["token_seen"] = token
        state["listings"] = state.get("listings", 0) + 1
        if repo != REPO:
            raise hf.HFError(f"list {repo!r}: repo is gated, private, or does not exist")
        files: list[dict[str, Any]] = state["files"]
        # Filter as the real seam does, so a test cannot pass on a file the
        # real listing would never have returned.
        return [f for f in files if str(f["filename"]).endswith(suffixes)]

    def _stream(
        url: str,
        dest: Path,
        *,
        token: str | None = None,
        on_progress: Callable[[int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> int:
        state["url_seen"], state["transfer_token_seen"] = url, token
        payload: bytes = state["payload"]
        step = max(1, len(payload) // int(state["chunks"]))
        dest.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with dest.open("wb") as fh:
            for start in range(0, len(payload), step):
                if is_cancelled is not None and is_cancelled():
                    raise hf.TransferCancelledError
                fh.write(payload[start : start + step])
                written += len(payload[start : start + step])
                if on_progress is not None:
                    on_progress(written)
        return written

    def _search(query: str, *, limit: int = 20, token: str | None = None) -> list[dict[str, Any]]:
        return [{"repo": f"{query}-GGUF", "limit": limit, "authenticated": token is not None}]

    monkeypatch.setattr(hf, "repo_files", _repo_files)
    monkeypatch.setattr(hf, "stream_to_file", _stream)
    monkeypatch.setattr(hf, "file_url", lambda repo, filename: f"https://example/{repo}/{filename}")
    monkeypatch.setattr(hf, "search", _search)
    return state


@pytest.fixture
def store(settings: Settings) -> jobs.JobStore:
    return jobs.JobStore(settings.jobs_dir)


def submit(
    store: jobs.JobStore, settings: Settings, filename: str = FILENAME, kind: str = "gguf"
) -> dict[str, Any]:
    return jobs.submit(
        store,
        settings,
        jobs.DownloadRequest(repo=REPO, filename=filename, actor="tester", kind=kind),
        background=False,
    )


# --- the staging -> verify -> promote discipline ------------------------------


@pytest.mark.usefixtures("hf_stub")
def test_download_promotes_only_after_verify(store: jobs.JobStore, settings: Settings) -> None:
    job = submit(store, settings)
    assert job["state"] == "done"
    assert job["verified"] == "sha256"
    assert job["progress_pct"] == 100.0
    target = settings.models_dir / FILENAME
    assert target.read_bytes() == PAYLOAD
    # Nothing is left behind in staging, and the .part name never reached gguf/.
    assert list(settings.staging_dir.iterdir()) == []


def test_corrupt_download_is_deleted_not_served(
    store: jobs.JobStore, settings: Settings, hf_stub: dict[str, Any]
) -> None:
    """A truncated file must never be mistaken for a model."""
    hf_stub["payload"] = b"truncated"  # sha will not match the published one
    job = submit(store, settings)
    assert job["state"] == "error"
    assert "sha256 mismatch" in job["error"]
    assert not (settings.models_dir / FILENAME).exists()
    assert list(settings.staging_dir.iterdir()) == []


def test_missing_lfs_digest_verifies_size_and_says_so(
    store: jobs.JobStore, settings: Settings, hf_stub: dict[str, Any]
) -> None:
    hf_stub["files"] = fake_files(sha=None)
    job = submit(store, settings)
    assert job["state"] == "done"
    assert job["verified"] == "size-only"


@pytest.mark.usefixtures("hf_stub")
def test_nested_repo_path_lands_flat(store: jobs.JobStore, settings: Settings) -> None:
    job = submit(store, settings, filename="nested/shard-Q4.gguf")
    assert job["state"] == "done"
    assert (settings.models_dir / "shard-Q4.gguf").is_file()


def test_traversal_filename_cannot_escape(settings: Settings) -> None:
    assert jobs.local_name("../../etc/passwd.gguf") == "passwd.gguf"
    assert (settings.models_dir / jobs.local_name("../../x.gguf")).parent == settings.models_dir


# --- submit-time refusals -----------------------------------------------------


@pytest.mark.usefixtures("hf_stub")
def test_refuses_existing_model(store: jobs.JobStore, settings: Settings) -> None:
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / FILENAME).write_bytes(b"already here")
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings)
    assert exc.value.status == 409
    assert (settings.models_dir / FILENAME).read_bytes() == b"already here"


@pytest.mark.usefixtures("hf_stub")
def test_refuses_when_disk_would_not_fit(
    store: jobs.JobStore, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Usage(NamedTuple):
        total: int
        used: int
        free: int

    # Free space equal to the file itself: it would "just fit", which is the
    # case the 1.2x headroom exists to refuse.
    monkeypatch.setattr(
        "gpudrome.jobs.shutil.disk_usage",
        lambda _p: Usage(total=100, used=99, free=len(PAYLOAD)),
    )
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings)
    assert exc.value.status == 507
    assert "not enough space" in str(exc.value)


@pytest.mark.usefixtures("hf_stub")
def test_refuses_unknown_file(store: jobs.JobStore, settings: Settings) -> None:
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings, filename="nope.gguf")
    assert exc.value.status == 404


def test_refuses_non_gguf(
    store: jobs.JobStore, settings: Settings, hf_stub: dict[str, Any]
) -> None:
    hf_stub["files"] = [{"filename": "README.md", "size_bytes": 10, "sha256": None}]
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings, filename="README.md")
    assert exc.value.status == 422


# --- cancel + interrupted -----------------------------------------------------


@pytest.mark.usefixtures("hf_stub")
def test_cancel_stops_transfer_and_leaves_nothing(store: jobs.JobStore, settings: Settings) -> None:
    record = store.create("download", {"repo": REPO, "filename": FILENAME, "size_bytes": 10})
    job_id = str(record["id"])
    store.update(job_id, state="running")
    store.request_cancel(job_id)
    jobs.run(store, settings, job_id)
    job = store.get(job_id)
    assert job is not None
    assert job["state"] == "cancelled"
    assert not (settings.models_dir / FILENAME).exists()
    assert list(settings.staging_dir.iterdir()) == []


def test_cancel_of_queued_job_never_runs(store: jobs.JobStore) -> None:
    record = store.create("download", {"repo": REPO, "filename": FILENAME})
    cancelled = store.request_cancel(str(record["id"]))
    assert cancelled is not None
    assert cancelled["state"] == "cancelled"


def test_job_from_a_dead_manager_reports_interrupted(settings: Settings) -> None:
    old = jobs.JobStore(settings.jobs_dir, run_id="run-before-the-restart")
    record = old.create("download", {"repo": REPO, "filename": FILENAME})
    old.update(str(record["id"]), state="running")
    after_restart = jobs.JobStore(settings.jobs_dir, run_id="run-after")
    job = after_restart.get(str(record["id"]))
    assert job is not None
    assert job["state"] == "interrupted"
    assert "restarted" in job["error"]


# --- API surface --------------------------------------------------------------


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))


def wait_for_terminal(client: TestClient, job_id: str, deadline_s: float = 5.0) -> dict[str, Any]:
    """The endpoint runs the job on a thread; poll it to a terminal state."""
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        job: dict[str, Any] = client.get(f"/api/jobs/{job_id}", headers=auth(READ_TOKEN)).json()
        if job["state"] in ("done", "error", "cancelled", "interrupted"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never finished: {job}")


@pytest.mark.usefixtures("hf_stub")
def test_api_download_runs_in_background_and_audits(client: TestClient, settings: Settings) -> None:
    resp = client.post(
        "/api/models/download",
        json={"repo": REPO, "filename": FILENAME},
        headers=auth(OPERATE_TOKEN),
    )
    assert resp.status_code == 200
    job = wait_for_terminal(client, resp.json()["id"])
    assert job["state"] == "done"
    assert (settings.models_dir / FILENAME).is_file()
    actions = [a["action"] for a in client.get("/api/audit", headers=auth(READ_TOKEN)).json()]
    assert f"download:{REPO}/{FILENAME}" in actions


@pytest.mark.usefixtures("hf_stub")
def test_api_scopes(client: TestClient) -> None:
    assert client.get("/api/models/search?q=qwen", headers=auth(READ_TOKEN)).status_code == 200
    assert client.get(f"/api/models/files?repo={REPO}", headers=auth(READ_TOKEN)).status_code == 200
    assert client.get("/api/jobs", headers=auth(READ_TOKEN)).status_code == 200
    # read must not be able to spend disk or delete.
    assert (
        client.post(
            "/api/models/download",
            json={"repo": REPO, "filename": FILENAME},
            headers=auth(READ_TOKEN),
        ).status_code
        == 403
    )
    assert client.delete("/api/models/x.gguf", headers=auth(READ_TOKEN)).status_code == 403


@pytest.mark.usefixtures("hf_stub")
def test_api_reports_hf_errors_as_502(client: TestClient) -> None:
    resp = client.get("/api/models/files?repo=google/gated", headers=auth(READ_TOKEN))
    assert resp.status_code == 502
    assert "gated" in resp.json()["detail"]


@pytest.mark.usefixtures("hf_stub")
def test_pinned_blocks_download_and_delete(client: TestClient, settings: Settings) -> None:
    settings.pinned_file.write_text('{"pinned": true, "reason": "demo"}')
    assert (
        client.post(
            "/api/models/download",
            json={"repo": REPO, "filename": FILENAME},
            headers=auth(OPERATE_TOKEN),
        ).status_code
        == 423
    )
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / FILENAME).touch()
    assert client.delete(f"/api/models/{FILENAME}", headers=auth(OPERATE_TOKEN)).status_code == 423


def test_status_reports_token_presence(client: TestClient, settings: Settings) -> None:
    assert client.get("/api/status", headers=auth(READ_TOKEN)).json()["hf_token"] is False
    settings.hf_token_file.write_text("hf_secret\n")
    assert client.get("/api/status", headers=auth(READ_TOKEN)).json()["hf_token"] is True


# --- delete -------------------------------------------------------------------


def test_delete_needs_confirm_and_frees_space(client: TestClient, settings: Settings) -> None:
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / FILENAME).write_bytes(PAYLOAD)
    first = client.delete(f"/api/models/{FILENAME}", headers=auth(OPERATE_TOKEN))
    assert first.status_code == 409
    assert (settings.models_dir / FILENAME).is_file()  # still there after the first leg
    token = first.json()["detail"]["confirm"]
    second = client.delete(
        f"/api/models/{FILENAME}", headers={**auth(OPERATE_TOKEN), "X-Confirm": token}
    )
    assert second.status_code == 200
    assert second.json()["freed_bytes"] == len(PAYLOAD)
    assert not (settings.models_dir / FILENAME).exists()


def test_delete_refuses_a_model_a_profile_uses(client: TestClient, settings: Settings) -> None:
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / FILENAME).touch()
    settings.profiles_dir.mkdir(parents=True, exist_ok=True)
    (settings.profiles_dir / "live.args").write_text(f"-m /models/{FILENAME}\n--port 8080\n")
    resp = client.delete(f"/api/models/{FILENAME}", headers=auth(OPERATE_TOKEN))
    assert resp.status_code == 409
    assert resp.json()["detail"]["referenced_by"] == ["live"]
    assert (settings.models_dir / FILENAME).is_file()


def test_delete_rejects_a_path(client: TestClient) -> None:
    resp = client.delete("/api/models/..%2F..%2Fetc%2Fpasswd", headers=auth(OPERATE_TOKEN))
    assert resp.status_code in (404, 422)


# --- staging visibility --------------------------------------------------------


def test_staging_lists_orphans(client: TestClient, settings: Settings) -> None:
    settings.staging_dir.mkdir(parents=True, exist_ok=True)
    (settings.staging_dir / "left-over.gguf.part").write_bytes(b"x" * 42)
    listing = client.get("/api/models/staging", headers=auth(READ_TOKEN)).json()
    assert listing == [
        {"name": "left-over.gguf.part", "size_bytes": 42, "is_dir": False, "orphan": True}
    ]


def test_staging_sees_leftover_directories(client: TestClient, settings: Settings) -> None:
    """A hand-made multi-shard pull leaves a tree, not a file. Listing only
    files would reproduce the blindness one level down — a real leftover on the live box
    (``glm52_i4/``) was invisible to the first cut of this endpoint."""
    shards = settings.staging_dir / "big-model-i4"
    (shards / "sub").mkdir(parents=True)
    (shards / "sub" / "shard-00001.gguf").write_bytes(b"y" * 100)
    (shards / "shard-00002.gguf").write_bytes(b"z" * 23)
    listing = client.get("/api/models/staging", headers=auth(READ_TOKEN)).json()
    assert listing == [{"name": "big-model-i4", "size_bytes": 123, "is_dir": True, "orphan": True}]


@pytest.mark.usefixtures("hf_stub")
def test_refuses_a_second_job_for_the_same_file(store: jobs.JobStore, settings: Settings) -> None:
    """Two jobs for one file share a .part path and race at promote time.
    Found live: a retried submit queued a duplicate behind the original."""
    store.create("download", {"repo": REPO, "filename": FILENAME, "state": "queued"})
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings)
    assert exc.value.status == 409
    assert "already downloading" in str(exc.value)


@pytest.mark.usefixtures("hf_stub")
def test_a_finished_job_does_not_block_a_refetch(store: jobs.JobStore, settings: Settings) -> None:
    record = store.create("download", {"repo": REPO, "filename": FILENAME})
    store.update(str(record["id"]), state="cancelled")
    assert submit(store, settings)["state"] == "done"


# --- the real transfer, against a local HTTP server ---------------------------
#
# Everything above fakes the HF seam, which is precisely where a bug would hide:
# these drive the actual httpx streaming code, the actual .part handling and the
# actual sha256 — over loopback, so still no network.


@pytest.fixture
def http_file(tmp_path: Path) -> Iterator[str]:
    body = PAYLOAD * 300
    root = tmp_path / "srv"
    root.mkdir()
    (root / "demo.gguf").write_bytes(body)

    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/demo.gguf"
    finally:
        server.shutdown()
        server.server_close()


def test_real_stream_writes_verifies_and_reports_progress(http_file: str, tmp_path: Path) -> None:
    seen: list[int] = []
    dest = tmp_path / "out.gguf.part"
    written = hf.stream_to_file(http_file, dest, on_progress=seen.append)
    assert written == len(PAYLOAD * 300)
    assert dest.stat().st_size == written
    assert seen
    assert seen[-1] == written
    assert hf.sha256_of(dest) == hashlib.sha256(PAYLOAD * 300).hexdigest()


def test_real_stream_honours_cancel(http_file: str, tmp_path: Path) -> None:
    dest = tmp_path / "out.gguf.part"
    with pytest.raises(hf.TransferCancelledError):
        hf.stream_to_file(http_file, dest, is_cancelled=lambda: True)


def test_real_stream_maps_http_error(http_file: str, tmp_path: Path) -> None:
    missing = http_file.replace("demo.gguf", "nope.gguf")
    with pytest.raises(hf.HFError) as exc:
        hf.stream_to_file(missing, tmp_path / "x.part")
    assert "HTTP 404" in str(exc.value)


def test_telemetry_warns_about_a_world_readable_token(
    client: TestClient, settings: Settings
) -> None:
    """The token landed 0664 on the live box and nothing said so."""
    settings.hf_token_file.write_text("hf_secret")
    settings.hf_token_file.chmod(0o664)
    warnings = client.get("/api/telemetry", headers=auth(READ_TOKEN)).json()["warnings"]
    assert any("should be 0600" in w for w in warnings)

    settings.hf_token_file.chmod(0o600)
    warnings = client.get("/api/telemetry", headers=auth(READ_TOKEN)).json()["warnings"]
    assert not any("0600" in w for w in warnings)


def test_no_token_no_warning(client: TestClient) -> None:
    warnings = client.get("/api/telemetry", headers=auth(READ_TOKEN)).json()["warnings"]
    assert not any("0600" in w for w in warnings)


# --- kinds: the render plane's .safetensors, kept apart from the GGUF store ----

ST_FILE = "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"


@pytest.fixture
def diffusion_stub(hf_stub: dict[str, Any]) -> dict[str, Any]:
    hf_stub["files"] = [
        *fake_files(),
        {"filename": ST_FILE, "size_bytes": len(PAYLOAD), "sha256": PAYLOAD_SHA},
        {"filename": "model.pth", "size_bytes": len(PAYLOAD), "sha256": PAYLOAD_SHA},
    ]
    return hf_stub


@pytest.mark.usefixtures("diffusion_stub")
def test_diffusion_lands_in_its_own_store_with_its_own_provenance(
    store: jobs.JobStore, settings: Settings
) -> None:
    job = submit(store, settings, filename=ST_FILE, kind="diffusion")
    assert job["state"] == "done"
    assert job["verified"] == "sha256"
    assert job["model_kind"] == "diffusion"
    assert job["kind"] == "download"  # the JOB type survives
    target = settings.data_root / "models" / "diffusion" / "wan2.2_ti2v_5B_fp16.safetensors"
    assert target.read_bytes() == PAYLOAD
    assert job["target"] == str(target)
    # The GGUF store and its registry never see it: /api/models, profiles and
    # verify all read those, and a foreign entry there would read as missing.
    assert not settings.models_dir.exists() or list(settings.models_dir.iterdir()) == []
    assert "wan2.2_ti2v_5B_fp16.safetensors" not in registry.load(settings.models_registry_file)
    recorded = registry.load(settings.kind_registry_file("diffusion"))
    assert recorded["wan2.2_ti2v_5B_fp16.safetensors"]["sha256"] == PAYLOAD_SHA
    assert list(settings.staging_dir.iterdir()) == []


@pytest.mark.parametrize("name", ["model.pth", "model.ckpt", "pytorch_model.bin"])
def test_diffusion_refuses_pickles_before_any_network_call(
    store: jobs.JobStore, settings: Settings, diffusion_stub: dict[str, Any], name: str
) -> None:
    """Loading a pickle runs code; a typo must not become a path onto the box."""
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings, filename=name, kind="diffusion")
    assert exc.value.status == 422
    assert "safetensors" in str(exc.value)
    assert diffusion_stub.get("listings", 0) == 0


@pytest.mark.usefixtures("diffusion_stub")
def test_gguf_kind_still_refuses_safetensors(store: jobs.JobStore, settings: Settings) -> None:
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings, filename=ST_FILE)
    assert exc.value.status == 422


@pytest.mark.usefixtures("hf_stub")
def test_unknown_kind_is_refused(store: jobs.JobStore, settings: Settings) -> None:
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings, kind="checkpoints")
    assert exc.value.status == 422
    assert "unknown kind" in str(exc.value)


@pytest.mark.usefixtures("diffusion_stub")
def test_existing_diffusion_file_is_refused(store: jobs.JobStore, settings: Settings) -> None:
    target_dir = settings.kind_dir("diffusion")
    target_dir.mkdir(parents=True)
    (target_dir / "wan2.2_ti2v_5B_fp16.safetensors").write_bytes(b"already here")
    with pytest.raises(jobs.JobError) as exc:
        submit(store, settings, filename=ST_FILE, kind="diffusion")
    assert exc.value.status == 409


@pytest.mark.usefixtures("hf_stub")
def test_a_record_from_before_kinds_promotes_as_gguf(
    store: jobs.JobStore, settings: Settings
) -> None:
    """A queued job written by the previous manager carries no ``kind``."""
    record = store.create(
        "download",
        {
            "repo": REPO,
            "filename": FILENAME,
            "size_bytes": len(PAYLOAD),
            "sha256_expected": PAYLOAD_SHA,
        },
    )
    jobs.run(store, settings, str(record["id"]))
    assert (settings.models_dir / FILENAME).read_bytes() == PAYLOAD
    assert FILENAME in registry.load(settings.models_registry_file)


def test_gguf_kind_dir_is_the_old_models_dir(settings: Settings) -> None:
    assert settings.kind_dir("gguf") == settings.models_dir
    assert settings.kind_registry_file("gguf") == settings.models_registry_file


@pytest.mark.usefixtures("diffusion_stub")
def test_api_files_and_download_take_a_kind(client: TestClient, settings: Settings) -> None:
    listed = client.get(
        f"/api/models/files?repo={REPO}&kind=diffusion", headers=auth(READ_TOKEN)
    ).json()
    assert [f["filename"] for f in listed] == [ST_FILE]
    default = client.get(f"/api/models/files?repo={REPO}", headers=auth(READ_TOKEN)).json()
    assert all(f["filename"].endswith(".gguf") for f in default)
    bad = client.get(f"/api/models/files?repo={REPO}&kind=nope", headers=auth(READ_TOKEN))
    assert bad.status_code == 422

    resp = client.post(
        "/api/models/download",
        json={"repo": REPO, "filename": ST_FILE, "kind": "diffusion"},
        headers=auth(OPERATE_TOKEN),
    )
    assert resp.status_code == 200
    job = wait_for_terminal(client, resp.json()["id"])
    assert job["state"] == "done"
    assert (settings.kind_dir("diffusion") / "wan2.2_ti2v_5B_fp16.safetensors").is_file()
    actions = [a["action"] for a in client.get("/api/audit", headers=auth(READ_TOKEN)).json()]
    assert f"download:{REPO}/{ST_FILE} [diffusion]" in actions


def test_real_repo_files_filters_by_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    """The listing filter is the seam every other test stubs out; drive the real one."""

    class Sib(NamedTuple):
        rfilename: str
        size: int
        lfs: Any

    class Info(NamedTuple):
        siblings: list[Sib]

    class Api:
        def model_info(self, *_args: Any, **_kwargs: Any) -> Info:
            return Info(
                [
                    Sib("a.gguf", 1, None),
                    Sib("b.safetensors", 2, None),
                    Sib("c.pth", 3, None),
                    Sib("README.md", 4, None),
                ]
            )

    monkeypatch.setattr(hf, "_api", lambda _token: Api())
    assert [f["filename"] for f in hf.repo_files("r")] == ["a.gguf"]
    names = [f["filename"] for f in hf.repo_files("r", suffixes=(".safetensors",))]
    assert names == ["b.safetensors"]
