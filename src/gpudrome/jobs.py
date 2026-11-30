# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Download jobs — the ``download`` slice of the §4.2 job type.

A multi-GB GGUF pull runs for minutes to hours, so submit returns a job id and
the record lives in ``/data/jobs/<id>.json``. This is deliberately *only* the
slice downloads need: no scheduler, no tenants, no priority classes. The record
shape is what the full §4.2 queue absorbs later, which is why it carries
``kind`` from day one.

Three rules the code enforces, each from an incident:

* **Verify, then promote.** Bytes land on ``models/staging/<name>.part`` and are
  renamed into ``models/<kind>/`` (``gguf/`` by default) only after the sha256
  matches. A truncated file
  can therefore never be picked up as a model (seen once: 51 GB of
  unusable shards sat in the served directory for three days, invisible because
  ``/api/models`` globs the top level only).
* **One at a time.** Parallel multi-GB pulls thrash the NVMe and make every
  progress number meaningless; the by-hand bake-off fetch was sequential for
  this reason.
* **Refuse rather than fill the disk.** ``/data`` hitting 89 % is the incident
  that motivated §4.7's GC policy; a download that cannot fit is rejected at
  submit time, not discovered at 95 %.

A job never survives a manager restart (§4.6 keeps the manager out of the data
path, so it stays a daemon thread and inference is untouched either way). One
left mid-flight by a dead process reports ``interrupted`` rather than a
``running`` that will never advance.
"""

import json
import os
import secrets
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from gpudrome import hf, registry
from gpudrome.settings import DEFAULT_KIND, MODEL_KINDS, Settings

# Serialised on purpose — see the module docstring.
_SLOT = threading.Semaphore(1)

# Persist progress at most this often; a 4 MiB chunk on a fast link would
# otherwise rewrite the record hundreds of times a second.
_PROGRESS_EVERY_S = 2.0
_PROGRESS_EVERY_PCT = 1.0

ACTIVE_STATES = ("queued", "running")


class JobError(RuntimeError):
    """A submit-time refusal, carrying the HTTP status the API should return."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class DownloadRequest:
    repo: str
    filename: str
    actor: str
    # Which store it lands in (``settings.MODEL_KINDS``); gguf unless asked.
    kind: str = DEFAULT_KIND


def _now() -> str:
    return datetime.now(UTC).isoformat()


class JobStore:
    """Job records on disk, one JSON per job.

    ``run_id`` identifies the manager process that owns the in-flight jobs; a
    record still marked active but stamped with a different run belongs to a
    process that is gone, and is reported as ``interrupted``.
    """

    def __init__(self, jobs_dir: Path, run_id: str | None = None) -> None:
        self.jobs_dir = jobs_dir
        self.run_id = run_id or secrets.token_hex(8)
        self._lock = threading.RLock()
        self._cancelled: set[str] = set()

    def _path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _write(self, record: dict[str, Any]) -> None:
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(str(record["id"]))
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2))
        os.replace(tmp, path)  # noqa: PTH105 — atomic rename is the point

    def _view(self, record: dict[str, Any]) -> dict[str, Any]:
        """Report a job left behind by a dead manager process honestly."""
        if record.get("state") in ACTIVE_STATES and record.get("run_id") != self.run_id:
            return {**record, "state": "interrupted", "error": "manager restarted mid-job"}
        return record

    def create(self, kind: str, fields: dict[str, Any]) -> dict[str, Any]:
        job_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(2)}"
        record = {
            "id": job_id,
            "kind": kind,
            "state": "queued",
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "error": None,
            "run_id": self.run_id,
            **fields,
        }
        with self._lock:
            self._write(record)
        return record

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            record = self._read(job_id)
            if record is None:
                raise KeyError(job_id)
            record.update(fields)
            self._write(record)
            return record

    def _read(self, job_id: str) -> dict[str, Any] | None:
        path = self._path(job_id)
        if not path.is_file():
            return None
        data: dict[str, Any] = json.loads(path.read_text())
        return data

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._read(job_id)
        return None if record is None else self._view(record)

    def all_jobs(self) -> list[dict[str, Any]]:
        if not self.jobs_dir.is_dir():
            return []
        out = []
        with self._lock:
            for path in self.jobs_dir.glob("*.json"):
                try:
                    out.append(self._view(json.loads(path.read_text())))
                except (OSError, json.JSONDecodeError):
                    continue
        return sorted(out, key=lambda r: str(r["id"]), reverse=True)

    def request_cancel(self, job_id: str) -> dict[str, Any] | None:
        """Ask a job to stop. Cooperative: the transfer loop notices per chunk."""
        with self._lock:
            record = self._read(job_id)
            if record is None:
                return None
            self._cancelled.add(job_id)
            if record["state"] == "queued":
                # Never started, so nothing will observe the flag — finish it here.
                record.update(state="cancelled", finished_at=_now())
            else:
                record["cancel_requested"] = True
            self._write(record)
            return self._view(record)

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancelled


def local_name(filename: str) -> str:
    """The basename a repo file gets on the box.

    Repo paths can be nested (``UD-Q3_K_M/model-00001-of-00003.gguf``); models
    live flat in ``models/<kind>/`` because that is what profiles reference and
    what ``/api/models`` can see. Taking the basename is also what keeps a
    crafted ``../../`` filename inside the models dir.
    """
    return PurePosixPath(filename).name


def active_targets(store: "JobStore") -> set[str]:
    """Local filenames that an unfinished job is already fetching.

    Across ALL kinds, deliberately: every kind shares one ``staging/`` and the
    ``.part`` name is the basename, so two kinds fetching the same basename at
    once would write one partial file.
    """
    return {local_name(str(j["filename"])) for j in store.all_jobs() if j["state"] in ACTIVE_STATES}


def staging_entries(staging_dir: Path, active: set[str]) -> list[dict[str, Any]]:
    """Everything sitting in staging, files *and* directories.

    Directories count: a multi-shard pull done by hand leaves a whole tree
    there, and listing only files reproduces that blindness one level down —
    which is exactly what a leftover ``glm52_i4/`` proved on the live box.
    """
    if not staging_dir.is_dir():
        return []
    out = []
    for path in sorted(staging_dir.iterdir()):
        if path.is_dir():
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        elif path.is_file():
            size = path.stat().st_size
        else:
            continue
        out.append(
            {
                "name": path.name,
                "size_bytes": size,
                "is_dir": path.is_dir(),
                # No live job is writing it, so it is disposable.
                "orphan": path.name not in active,
            }
        )
    return out


def suffixes_for(kind: str) -> tuple[str, ...]:
    """The suffixes *kind* accepts, or a 422 for a kind that does not exist."""
    if kind not in MODEL_KINDS:
        raise JobError(422, f"unknown kind {kind!r}; known: {', '.join(sorted(MODEL_KINDS))}")
    return MODEL_KINDS[kind]


def _check_name(req: DownloadRequest) -> None:
    """Kind and suffix, before any network call: a refusal costs nothing."""
    suffixes = suffixes_for(req.kind)
    if not local_name(req.filename).endswith(suffixes):
        raise JobError(
            422, f"not a {req.kind} file (accepts {', '.join(suffixes)}): {req.filename}"
        )


def _precheck(
    store: "JobStore", settings: Settings, req: DownloadRequest, size: int | None
) -> None:
    name = local_name(req.filename)
    target_dir = settings.kind_dir(req.kind)
    if (target_dir / name).exists():
        raise JobError(409, f"already in the registry: {req.kind}/{name}")
    if name in active_targets(store):
        # Two jobs for one file share a .part path and would race at promote
        # time; the second is never what the caller wanted anyway.
        raise JobError(409, f"already downloading: {name}")
    if size is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(target_dir).free
        needed = int(size * settings.disk_headroom)
        if free < needed:
            raise JobError(
                507,
                f"not enough space: {name} needs ~{needed / 1e9:.1f} GB "
                f"(size x{settings.disk_headroom}), {free / 1e9:.1f} GB free",
            )


def submit(
    store: JobStore,
    settings: Settings,
    req: DownloadRequest,
    *,
    background: bool = True,
) -> dict[str, Any]:
    """Validate, record, and (by default) start a download job."""
    _check_name(req)
    token = hf.read_token(settings.hf_token_file)
    listing = hf.repo_files(req.repo, token=token, suffixes=suffixes_for(req.kind))
    files = {f["filename"]: f for f in listing}
    meta = files.get(req.filename)
    if meta is None:
        raise JobError(404, f"no such {req.kind} file in {req.repo}: {req.filename}")
    size = meta["size_bytes"]
    _precheck(store, settings, req, size)
    record = store.create(
        "download",
        {
            "repo": req.repo,
            "filename": req.filename,
            # ``model_kind``, not ``kind``: the record's ``kind`` is the JOB type
            # ("download", set by JobStore.create) and must not be overwritten.
            "model_kind": req.kind,
            "target": str(settings.kind_dir(req.kind) / local_name(req.filename)),
            "actor": req.actor,
            "size_bytes": size,
            "downloaded_bytes": 0,
            "progress_pct": 0.0,
            "sha256_expected": meta["sha256"],
            "verified": None,
        },
    )
    job_id = str(record["id"])
    if background:
        threading.Thread(target=run, args=(store, settings, job_id), daemon=True).start()
    else:
        run(store, settings, job_id)
    got = store.get(job_id)
    return got if got is not None else record


def _progress_reporter(store: JobStore, job_id: str, size: int | None) -> Any:
    """Throttled progress writer for the transfer loop."""
    state = {"at": 0.0, "pct": -1.0}

    def report(done: int) -> None:
        pct = round(100 * done / size, 1) if size else 0.0
        now = time.monotonic()
        if now - state["at"] < _PROGRESS_EVERY_S and pct - state["pct"] < _PROGRESS_EVERY_PCT:
            return
        state["at"], state["pct"] = now, pct
        store.update(job_id, downloaded_bytes=done, progress_pct=pct)

    return report


def _finish_error(store: JobStore, job_id: str, part: Path, message: str) -> None:
    part.unlink(missing_ok=True)
    store.update(job_id, state="error", error=message, finished_at=_now())


def run(store: JobStore, settings: Settings, job_id: str) -> None:
    """Execute a download job: stream -> verify -> atomic promote."""
    record = store.get(job_id)
    if record is None:
        return
    part = settings.staging_dir / f"{local_name(str(record['filename']))}.part"
    with _SLOT:
        if store.is_cancelled(job_id):
            store.update(job_id, state="cancelled", finished_at=_now())
            return
        store.update(job_id, state="running", started_at=_now())
        try:
            _transfer_and_promote(store, settings, record, part)
        except hf.TransferCancelledError:
            part.unlink(missing_ok=True)
            store.update(job_id, state="cancelled", finished_at=_now())
        except (hf.HFError, OSError) as exc:
            _finish_error(store, job_id, part, f"{type(exc).__name__}: {exc}")


def _transfer_and_promote(
    store: JobStore, settings: Settings, record: dict[str, Any], part: Path
) -> None:
    job_id = str(record["id"])
    repo, filename = str(record["repo"]), str(record["filename"])
    size = record.get("size_bytes")
    token = hf.read_token(settings.hf_token_file)
    written = hf.stream_to_file(
        hf.file_url(repo, filename),
        part,
        token=token,
        on_progress=_progress_reporter(store, job_id, size),
        is_cancelled=lambda: store.is_cancelled(job_id),
    )
    expected_sha = record.get("sha256_expected")
    if expected_sha:
        actual = hf.sha256_of(part)
        if actual != expected_sha:
            _finish_error(
                store,
                job_id,
                part,
                f"sha256 mismatch: expected {expected_sha}, got {actual} — partial deleted",
            )
            return
        verified = "sha256"
    else:
        # No LFS digest published: size is all there is to check, and the record
        # says so rather than implying a verification that did not happen.
        if size is not None and written != size:
            _finish_error(store, job_id, part, f"size mismatch: expected {size}, got {written}")
            return
        verified = "size-only"
    # A record written before kinds existed has no ``kind``: it was a GGUF.
    kind = str(record.get("model_kind") or DEFAULT_KIND)
    target = settings.kind_dir(kind) / local_name(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part, target)  # noqa: PTH105 — atomic promote is the point
    # Provenance belongs to the *served file*, not to the transfer. Everything
    # needed is in hand right here, and it used to be left in the job record —
    # which is why a box cannot say what its older models are.
    registry.record(
        settings.kind_registry_file(kind),
        target.name,
        sha256=str(expected_sha) if expected_sha else hf.sha256_of(target),
        size_bytes=written,
        when=_now(),
        source_repo=repo,
        revision=str(record["revision"]) if record.get("revision") else None,
        verified=verified,
    )
    store.update(
        job_id,
        state="done",
        downloaded_bytes=written,
        progress_pct=100.0,
        verified=verified,
        finished_at=_now(),
    )
