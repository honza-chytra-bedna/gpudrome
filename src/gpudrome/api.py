# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The /api surface: status, telemetry, models, profiles, pinned mode, audit
tail, plus the serving plane — instances, drift, converge (the engine seam)."""

import hashlib
import json
import re
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from gpudrome import (
    __version__,
    audit,
    catalog,
    confirm,
    engine,
    hf,
    jobs,
    pinned,
    preflight,
    profiles,
    reconcile,
    registry,
    services,
    spikes,
    telemetry,
)
from gpudrome.auth import Actor, Scope, require_scope
from gpudrome.settings import DEFAULT_KIND, Settings


@asynccontextmanager
async def _gpu_sampling(app: FastAPI) -> AsyncIterator[None]:
    """Sample the GPU for as long as the app runs, whether or not anyone looks."""
    history = telemetry.GpuHistory()
    app.state.gpu_history = history
    history.start()
    try:
        yield
    finally:
        history.stop()


router = APIRouter(prefix="/api", lifespan=_gpu_sampling)

ReadActor = Annotated[Actor, Depends(require_scope(Scope.READ))]
OperateActor = Annotated[Actor, Depends(require_scope(Scope.OPERATE))]
AdminActor = Annotated[Actor, Depends(require_scope(Scope.ADMIN))]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _settings(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def _jobs(request: Request) -> jobs.JobStore:
    return request.app.state.jobs  # type: ignore[no-any-return]


@router.get("/status")
def status(request: Request, _actor: ReadActor) -> dict[str, Any]:
    st = _settings(request)
    profs = profiles.load_profiles(st.profiles_dir, st.models_dir)
    return {
        "service": "gpudrome",
        "version": __version__,
        "pinned": pinned.get(st.pinned_file),
        "profiles": len(profs),
        "profiles_with_issues": sorted(p.name for p in profs if p.issues),
        "models": len(list(st.models_dir.glob("*.gguf"))) if st.models_dir.is_dir() else 0,
        "instances": [inst.name for inst in engine.ps() if inst.state == "running"],
        # Whether gated-repo downloads can work at all — the token's presence,
        # never its value.
        "hf_token": hf.read_token(st.hf_token_file) is not None,
        # Which revision everything above is being judged against.
        "catalog": catalog.provenance(st.configs_dir),
    }


@router.get("/telemetry")
def get_telemetry(request: Request, _actor: ReadActor) -> dict[str, Any]:
    st = _settings(request)
    snapshot = telemetry.snapshot(st.data_root)
    # Secrets-hygiene rides on the channel operators already read for warnings.
    loose_token = hf.token_permissions_warning(st.hf_token_file)
    if loose_token:
        snapshot["warnings"] = [*snapshot["warnings"], loose_token]
    return snapshot


@router.get("/gpu/history/telemetry")
def gpu_history(request: Request, _actor: ReadActor, since: float | None = None) -> dict[str, Any]:
    history = getattr(request.app.state, "gpu_history", None) or telemetry.GpuHistory()
    return history.view(since)


@router.get("/whoami")
def whoami(actor: ReadActor) -> dict[str, Any]:
    """Who the token is and everything it may do, implications expanded, so a
    client need not probe admin endpoints. Never the token or its hash."""
    order = (Scope.ADMIN, Scope.OPERATE, Scope.JOBS, Scope.READ)
    return {"name": actor.name, "scopes": [s.value for s in order if actor.grants(s)]}


@router.get("/models")
def list_models(request: Request, _actor: ReadActor) -> list[dict[str, Any]]:
    """Served artifacts, each with what we know it *is*.

    Listing never hashes: these are multi-gigabyte files. ``sha256`` here is the
    recorded claim, and ``POST /api/models/verify`` is what re-measures it.
    A model with no record reports nulls rather than being silently plain —
    "we do not know what this is" is a fact worth showing.
    """
    st = _settings(request)
    if not st.models_dir.is_dir():
        return []
    recorded = registry.load(st.models_registry_file)
    out = []
    for p in sorted(st.models_dir.glob("*.gguf")):
        entry = recorded.get(p.name, {})
        out.append(
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": entry.get("sha256"),
                "source_repo": entry.get("source_repo"),
                "revision": entry.get("revision"),
                "recorded_at": entry.get("recorded_at"),
            }
        )
    return out


@router.post("/models/verify")
def verify_models(
    request: Request,
    actor: OperateActor,
    backfill: bool = False,
    name: str | None = None,
) -> dict[str, Any]:
    """Re-hash what is on disk and compare it to the registry.

    Operate scope and a POST because it is expensive, not because it mutates
    serving: hashing the 12B costs ~30 s. ``backfill`` records a hash for files
    that have none — a claim about *identity* measured from the bytes, never
    about origin, so it cannot invent a provenance we do not have.
    """
    st = _settings(request)
    results = registry.verify(
        st.models_dir,
        st.models_registry_file,
        when=_now_iso(),
        backfill=backfill,
        only=name,
    )
    summary: dict[str, int] = {}
    for row in results:
        key = str(row["status"])
        summary[key] = summary.get(key, 0) + 1
    audit.record(
        st.audit_db,
        actor.name,
        f"models:verify{':backfill' if backfill else ''}",
        {"summary": summary},
        "ok",
    )
    return {"results": results, "summary": summary}


@router.get("/profiles")
def list_profiles(request: Request, _actor: ReadActor) -> list[dict[str, Any]]:
    st = _settings(request)
    return [
        {"name": p.name, "model_refs": p.model_refs, "issues": p.issues}
        for p in profiles.load_profiles(st.profiles_dir, st.models_dir)
    ]


@router.get("/audit")
def audit_tail(request: Request, _actor: ReadActor, limit: int = 50) -> list[dict[str, Any]]:
    return audit.tail(_settings(request).audit_db, limit=min(limit, 500))


class PinRequest(BaseModel):
    pinned: bool
    reason: str


@router.post("/pinned")
def set_pinned(
    request: Request,
    body: PinRequest,
    actor: AdminActor,
    x_confirm: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    """Enter/exit pinned (demo) mode. Disruptive -> confirm two-step."""
    st = _settings(request)
    action = f"pinned:{body.pinned}"
    if x_confirm is None or not confirm.check_token(st.confirm_secret_file, action, x_confirm):
        token = confirm.make_token(st.confirm_secret_file, action)
        audit.record(st.audit_db, actor.name, action, {"reason": body.reason}, "confirm-required")
        raise HTTPException(
            status_code=409,
            detail={
                "confirm_required": True,
                "action": action,
                "confirm": token,
                "expires_in_s": 2 * confirm.WINDOW_S,
            },
        )
    state = pinned.set_(st.pinned_file, pinned=body.pinned, reason=body.reason, actor=actor.name)
    audit.record(st.audit_db, actor.name, action, {"reason": body.reason}, "ok")
    return state


def guard_unpinned(settings: Settings) -> None:
    """Raise 423 while the box is pinned — call from every disruptive endpoint."""
    state = pinned.get(settings.pinned_file)
    if state.get("pinned"):
        raise HTTPException(
            status_code=423,
            detail={"pinned": state, "hint": "box is pinned (demo mode); unpin first"},
        )


# --- serving plane (engine seam) ---------------------------------------------


def _require_confirm(st: Settings, actor: Actor, action: str, x_confirm: str | None) -> None:
    """Shared confirm two-step: 409 with a fresh token unless *x_confirm* checks."""
    if x_confirm is not None and confirm.check_token(st.confirm_secret_file, action, x_confirm):
        return
    token = confirm.make_token(st.confirm_secret_file, action)
    audit.record(st.audit_db, actor.name, action, {}, "confirm-required")
    raise HTTPException(
        status_code=409,
        detail={
            "confirm_required": True,
            "action": action,
            "confirm": token,
            "expires_in_s": 2 * confirm.WINDOW_S,
        },
    )


def _instance_row(inst: engine.Instance) -> dict[str, Any]:
    if inst.state == "running":
        inst.healthy = engine.health(inst.port, inst.health_path)
        # What is actually answering, asked of the process itself. None for
        # engines with no /props (whisperx) — same convention as healthy.
        inst.engine_build = engine.engine_build(inst.port)
    else:
        # A finished container's outcome: exit code and when it ran. Best
        # effort — a failed inspect must not take the whole listing down.
        try:
            info = engine.inspect_state(inst.name)
        except engine.EngineError:
            info = {}
        inst.exit_code = info.get("exit_code")  # type: ignore[assignment]
        inst.started_at = info.get("started_at")  # type: ignore[assignment]
        inst.finished_at = info.get("finished_at")  # type: ignore[assignment]
    return {
        "name": inst.name,
        "container_id": inst.container_id,
        "state": inst.state,
        "status": inst.status,
        "port": inst.port,
        "healthy": inst.healthy,
        "spec_sha": inst.spec_sha,
        "image": inst.image,
        "image_id": inst.image_id,
        "engine_build": inst.engine_build,
        "restart": inst.restart,
        "one_shot": inst.one_shot,
        "exit_code": inst.exit_code,
        "started_at": inst.started_at,
        "finished_at": inst.finished_at,
    }


@router.get("/instances")
def list_instances(_actor: ReadActor) -> list[dict[str, Any]]:
    return [_instance_row(inst) for inst in engine.ps()]


@router.get("/instances/{name}")
def get_instance(name: str, _actor: ReadActor) -> dict[str, Any]:
    """One instance — what ``gdr run --wait`` polls for a one-shot's outcome."""
    for inst in engine.ps():
        if inst.name == name:
            return _instance_row(inst)
    raise HTTPException(status_code=404, detail=f"no managed instance: {name}")


MAX_LOG_TAIL = 20_000
MAX_LOG_BYTES = 1_000_000


@router.get("/instances/{name}/logs")
def instance_logs(name: str, _actor: ReadActor, tail: int = 200) -> dict[str, Any]:
    """The tail of a container's output, so a lane reads its own run without ssh.

    Capped in lines and bytes: a runaway job can write gigabytes, and this
    response is JSON in memory.
    """
    if not any(inst.name == name for inst in engine.ps()):
        raise HTTPException(status_code=404, detail=f"no managed instance: {name}")
    tail = max(1, min(tail, MAX_LOG_TAIL))
    try:
        text = engine.logs(name, tail)
    except engine.EngineError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    truncated = len(text.encode()) > MAX_LOG_BYTES
    if truncated:
        text = text.encode()[-MAX_LOG_BYTES:].decode(errors="replace")
    return {"name": name, "tail": tail, "truncated": truncated, "logs": text}


@router.get("/engine")
def engine_state(request: Request, _actor: ReadActor) -> dict[str, Any]:
    """What engine is declared, what it resolves to, and what is actually serving.

    Three different facts that were previously impossible to compare: the
    declaration lived in code, the resolution was implicit in whatever
    ``docker pull`` last did, and the running build was only visible by curling
    a serving port. Answering them side by side is the point — a mismatch
    between declared and serving is the interesting state, and it is exactly
    the one the box could not report while llama.cpp sat 243 builds behind.

    Deliberately read-only. There is no update action here and should not be:
    an engine bump changes model behaviour, so it goes through a reviewed
    change to desired state, drift, and the capability gate — not a verb.
    """
    st = _settings(request)
    image, source = _engine_image(st)
    running = [
        {
            "name": inst.name,
            "image": inst.image,
            "image_id": inst.image_id,
            "engine_build": engine.engine_build(inst.port),
        }
        for inst in engine.ps()
        if inst.state == "running"
    ]
    warnings = [w for w in (reconcile.floating_tag_warning(image),) if w]
    # A container still running an image id the tag no longer resolves to has
    # already diverged from the declaration, whatever the tag says.
    resolved = engine.image_id(image)
    if resolved and any(r["image"] == image and r["image_id"] != resolved for r in running):
        warnings.append(
            f"a running container was started from an older {image!r} than the tag resolves to now"
        )
    return {
        "declared_image": image,
        "declared_by": source,
        "resolves_to": resolved,
        "running": running,
        "warnings": warnings,
    }


@router.get("/services")
def list_services(request: Request, _actor: ReadActor) -> list[dict[str, Any]]:
    st = _settings(request)
    return [
        {
            "name": svc.name,
            "image": svc.spec.image if svc.spec else None,
            "port": svc.spec.port if svc.spec else None,
            "issues": svc.issues,
        }
        for svc in services.load_services(st.services_dir)
    ]


def _engine_image(st: Settings) -> tuple[str, str]:
    """The engine image in force, and where it came from.

    Declared beats the settings default, so the repo is master here as it is for
    everything else. A box with no declaration keeps the previous behaviour.
    """
    declared = reconcile.load_engine_image(st.desired_state_file)
    if declared:
        return declared, "desired-state"
    return st.llama_image, "settings-default"


def _catalog(st: Settings) -> dict[str, reconcile.Entry]:
    # Cheap size-only tripwire: a model whose bytes no longer match its record
    # must not quietly serve. Hashing every GGUF here would cost minutes.
    suspect = registry.mismatches(st.models_dir, st.models_registry_file)
    profs = profiles.load_profiles(st.profiles_dir, st.models_dir, suspect)
    svcs = services.load_services(st.services_dir)
    image, _source = _engine_image(st)
    return reconcile.catalog(profs, svcs, str(st.models_dir), image, st.engine_bind_host)


def _build_plan(st: Settings) -> tuple[list[str], reconcile.Plan]:
    """(desired, plan), or 409: without a catalog there is no plan to show or apply."""
    try:
        desired = reconcile.load_desired(st.desired_state_file)
        cat = _catalog(st)
        reconcile.require_entries(desired, cat, st.configs_dir)
    except reconcile.CatalogMissingError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "catalog_missing": True,
                "reason": str(exc),
                "catalog": catalog.provenance(st.configs_dir),
            },
        ) from exc
    # Resolve each distinct image once, here, so plan() stays pure. Without this
    # a rebuilt or re-pulled image behind an unchanged tag is invisible to drift
    # forever — the spec sha only covers the tag string.
    images = {entry.spec.image for entry in cat.values() if entry.spec is not None}
    image_ids = {img: found for img in images if (found := engine.image_id(img)) is not None}
    return desired, reconcile.plan(desired, cat, engine.ps(), image_ids)


@router.get("/drift")
def drift(request: Request, _actor: ReadActor) -> dict[str, Any]:
    """The converge plan, plus the provenance of the reference it was computed
    against. An empty plan means "matches the catalog on disk" — which equals
    "matches the repo" only when that catalog is fresh, so callers must be able
    to tell the two apart (see ``catalog.stale``)."""
    st = _settings(request)
    desired, the_plan = _build_plan(st)
    return {
        "desired": desired,
        **the_plan.as_dict(),
        "catalog": catalog.provenance(st.configs_dir),
    }


@router.post("/catalog/sync")
def sync_catalog(request: Request, actor: OperateActor) -> dict[str, Any]:
    """Pull the catalog from git — the supported replacement for rsync/scp.

    Not pin-guarded: this updates the *reference*, never what is serving.
    Applying it is ``converge``, which is pin-guarded and stays a separate,
    deliberate act — a merged PR must never change what serves by itself.
    """
    st = _settings(request)
    try:
        result = catalog.sync(st.configs_dir)
    except catalog.CatalogError as exc:
        audit.record(st.audit_db, actor.name, "catalog:sync", {}, f"error: {exc}")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    audit.record(
        st.audit_db,
        actor.name,
        "catalog:sync",
        {"before": result["before"], "after": result["after"]},
        "ok",
    )
    return result


@router.post("/converge")
def converge(
    request: Request,
    actor: OperateActor,
    x_confirm: Annotated[str | None, Header()] = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Converge the box to desired state. Destructive plans need the two-step;
    the confirm token is bound to the plan signature, so drift between the dry
    run and the confirm invalidates the token (TOCTOU guard).

    Refuses without a readable desired state, with no override: "no catalog"
    must never become "stop everything".

    Refuses on a dirty catalog: local edits shadowing git mean the box would be
    reconciling toward something nobody reviewed, which is the opposite of
    desired-state management. ``allow_dirty=true`` overrides and is audited.
    """
    st = _settings(request)
    guard_unpinned(st)
    prov = catalog.provenance(st.configs_dir)
    if prov["dirty"] and not allow_dirty:
        audit.record(st.audit_db, actor.name, "converge", {"catalog": prov}, "refused: dirty")
        raise HTTPException(
            status_code=409,
            detail={
                "catalog_dirty": True,
                "catalog": prov,
                "hint": "local edits shadow git; run catalog sync, or pass allow_dirty=true",
            },
        )
    if prov["dirty"]:
        audit.record(st.audit_db, actor.name, "converge", {"catalog": prov}, "dirty-override")
    try:
        _desired, the_plan = _build_plan(st)
    except HTTPException:
        audit.record(
            st.audit_db, actor.name, "converge", {"catalog": prov}, "refused: catalogue missing"
        )
        raise
    if the_plan.empty:
        return {"converged": True, "plan": the_plan.as_dict(), "report": [], "catalog": prov}
    if the_plan.destructive:
        _require_confirm(st, actor, f"converge:{the_plan.signature()}", x_confirm)
    report = reconcile.apply(the_plan, _catalog(st))
    outcome = "ok" if all(r["outcome"] == "ok" for r in report) else "partial"
    audit.record(
        st.audit_db,
        actor.name,
        "converge",
        {"plan": the_plan.as_dict(), "catalog_rev": prov["rev"]},
        outcome,
    )
    return {
        "converged": outcome == "ok",
        "plan": the_plan.as_dict(),
        "report": report,
        "catalog": prov,
    }


def _startable(st: Settings, name: str) -> reconcile.Entry:
    entry = _catalog(st).get(name)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown profile/service: {name}")
    if entry.issues or entry.spec is None:
        raise HTTPException(status_code=422, detail={"profile": name, "issues": entry.issues})
    return entry


def _gpu_preflight(st: Settings, actor: Actor, action: str, spec: engine.ServiceSpec) -> None:
    """Refuse (409, audited) a GPU start that cannot fit; never stops anything."""
    refusal = preflight.check(spec, telemetry.gpu(), engine.ps())
    if refusal is not None:
        audit.record(st.audit_db, actor.name, action, refusal, f"refused: {refusal['message']}")
        raise HTTPException(status_code=409, detail=refusal)


@router.post("/instances/{name}/start")
def start_instance(request: Request, name: str, actor: OperateActor) -> dict[str, Any]:
    """Ad-hoc start (bench runs etc.) — shows up as drift until desired-state
    catches up; that is the point, not a bug."""
    st = _settings(request)
    guard_unpinned(st)
    spec = _startable(st, name).spec
    assert spec is not None  # noqa: S101 — _startable refuses a spec-less entry
    _gpu_preflight(st, actor, f"start:{name}", spec)
    try:
        if spec.one_shot:
            engine.remove_if_exited(name)  # the previous run's leftover
        container_id = engine.start(spec)
    except engine.EngineError as exc:
        audit.record(st.audit_db, actor.name, f"start:{name}", {}, f"error: {exc}")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    audit.record(st.audit_db, actor.name, f"start:{name}", {"container_id": container_id}, "ok")
    return {"profile": name, "container_id": container_id}


ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
MAX_RUN_ENV = 32
MAX_ENV_VALUE = 4096


class RunBody(BaseModel):
    env: dict[str, str] = {}


@router.post("/instances/{name}/run")
def run_instance(
    request: Request, name: str, actor: OperateActor, body: RunBody | None = None
) -> dict[str, Any]:
    """Start a ONE-SHOT service (``restart: "no"``) with optional per-run env.

    Returns as soon as the container is started; the outcome (exit code, times)
    is on ``GET /instances/{name}``. Refuses: while pinned, for a service that is
    not a one-shot (``start`` is for those), while a run is in flight, and when
    the GPU preflight says it will not fit. It never stops a serving profile, so
    there is no confirm step — the preflight names what to ``gdr stop`` instead.

    The audit row records the env KEYS and a sha256 of the whole env, not the
    values: a run env is where a token is most likely to be passed.
    """
    st = _settings(request)
    action = f"run:{name}"
    guard_unpinned(st)
    spec = _startable(st, name).spec
    assert spec is not None  # noqa: S101 — _startable refuses a spec-less entry
    if not spec.one_shot:
        raise HTTPException(
            status_code=422,
            detail=f'{name} is not a one-shot service (needs `restart: "no"`); use start',
        )
    env = (body or RunBody()).env
    bad = [
        k for k, v in env.items() if not ENV_KEY.fullmatch(k) or len(v) > MAX_ENV_VALUE or "\0" in v
    ]
    if bad or len(env) > MAX_RUN_ENV:
        raise HTTPException(
            status_code=422,
            detail=f"bad run env (keys must match {ENV_KEY.pattern}, "
            f"<= {MAX_RUN_ENV} entries, values <= {MAX_ENV_VALUE} chars): {sorted(bad)}",
        )
    audit_info = {
        "env_keys": sorted(env),
        "env_sha256": hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest(),
    }
    if any(i.name == name and i.state == "running" for i in engine.ps()):
        audit.record(st.audit_db, actor.name, action, audit_info, "refused: already running")
        raise HTTPException(status_code=409, detail={"already_running": name})
    _gpu_preflight(st, actor, action, spec)
    try:
        engine.remove_if_exited(name)  # the previous run's leftover
        container_id = engine.start(spec, tuple(sorted(env.items())))
    except engine.EngineError as exc:
        audit.record(st.audit_db, actor.name, action, audit_info, f"error: {exc}")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    audit.record(
        st.audit_db, actor.name, action, {**audit_info, "container_id": container_id}, "ok"
    )
    return {"profile": name, "container_id": container_id, "state": "running"}


@router.get("/models/staging")
def list_staging(request: Request, _actor: ReadActor) -> list[dict[str, Any]]:
    """What is in flight or left over in ``models/staging``.

    Exists because the alternative is what happened before it did: a
    partial that no surface could see. A ``.part`` with no active job is an
    orphan — safe to delete, and visible here rather than only to ``du``.
    """
    active = {name + ".part" for name in jobs.active_targets(_jobs(request))}
    return jobs.staging_entries(_settings(request).staging_dir, active)


@router.get("/models/search")
def search_models(
    request: Request, _actor: ReadActor, q: str, limit: int = 20
) -> list[dict[str, Any]]:
    st = _settings(request)
    try:
        return hf.search(q, limit=min(limit, 100), token=hf.read_token(st.hf_token_file))
    except hf.HFError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/models/files")
def list_repo_files(
    request: Request, _actor: ReadActor, repo: str, kind: str = DEFAULT_KIND
) -> list[dict[str, Any]]:
    """Files of *kind* in *repo* (GGUF by default), with sizes and the sha256 a
    download verifies against.

    ``repo`` is a query parameter, not a path segment, because a repo id
    contains a slash (``unsloth/Qwen3.5-4B-GGUF``).
    """
    st = _settings(request)
    try:
        suffixes = jobs.suffixes_for(kind)
    except jobs.JobError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    try:
        return hf.repo_files(repo, token=hf.read_token(st.hf_token_file), suffixes=suffixes)
    except hf.HFError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class DownloadBody(BaseModel):
    repo: str
    filename: str
    kind: str = DEFAULT_KIND


@router.post("/models/download")
def download_model(request: Request, body: DownloadBody, actor: OperateActor) -> dict[str, Any]:
    """Submit a download job. Returns immediately with the job record.

    Pin-guarded: §4.2 has pinned mode refuse batch admissions, and a multi-GB
    pull saturating the NVMe during a demo is exactly the surprise that rule
    exists to prevent. Serving is untouched either way.
    """
    st = _settings(request)
    guard_unpinned(st)
    # The gguf action string is unchanged, so existing audit readers still match.
    suffix = "" if body.kind == DEFAULT_KIND else f" [{body.kind}]"
    action = f"download:{body.repo}/{body.filename}{suffix}"
    try:
        record = jobs.submit(
            _jobs(request),
            st,
            jobs.DownloadRequest(
                repo=body.repo, filename=body.filename, actor=actor.name, kind=body.kind
            ),
        )
    except jobs.JobError as exc:
        audit.record(st.audit_db, actor.name, action, {}, f"refused: {exc}")
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except hf.HFError as exc:
        audit.record(st.audit_db, actor.name, action, {}, f"error: {exc}")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    audit.record(st.audit_db, actor.name, action, {"job": record["id"]}, "submitted")
    return record


@router.get("/jobs")
def list_jobs(request: Request, _actor: ReadActor) -> list[dict[str, Any]]:
    return _jobs(request).all_jobs()


@router.get("/jobs/{job_id}")
def get_job(request: Request, job_id: str, _actor: ReadActor) -> dict[str, Any]:
    record = _jobs(request).get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no such job: {job_id}")
    return record


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str, actor: OperateActor) -> dict[str, Any]:
    """Cancel is cooperative (the transfer notices per chunk) and needs no
    confirm two-step: stopping a download is the safe direction."""
    st = _settings(request)
    record = _jobs(request).request_cancel(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no such job: {job_id}")
    audit.record(st.audit_db, actor.name, f"job-cancel:{job_id}", {}, "ok")
    return record


@router.delete("/models/{name}")
def delete_model(
    request: Request,
    name: str,
    actor: OperateActor,
    x_confirm: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    """Delete a GGUF. Downloads only ever add; without this, ``/data`` fills and
    the only remedy is ssh — which is the thing this manager replaces."""
    st = _settings(request)
    guard_unpinned(st)
    if name != Path(name).name:
        raise HTTPException(status_code=422, detail="model name must be a bare filename")
    path = st.models_dir / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no such model: {name}")
    used_by = [
        p.name
        for p in profiles.load_profiles(st.profiles_dir, st.models_dir)
        if name in p.model_refs
    ]
    if used_by:
        raise HTTPException(
            status_code=409,
            detail={"model": name, "referenced_by": used_by, "hint": "remove the profiles first"},
        )
    _require_confirm(st, actor, f"model-rm:{name}", x_confirm)
    size = path.stat().st_size
    path.unlink()
    audit.record(st.audit_db, actor.name, f"model-rm:{name}", {"size_bytes": size}, "ok")
    return {"deleted": name, "freed_bytes": size}


@router.post("/instances/{name}/stop")
def stop_instance(
    request: Request,
    name: str,
    actor: OperateActor,
    x_confirm: Annotated[str | None, Header()] = None,
) -> dict[str, Any]:
    st = _settings(request)
    guard_unpinned(st)
    inst = next((i for i in engine.ps() if i.name == name), None)
    if inst is None:
        raise HTTPException(status_code=404, detail=f"no managed instance: {name}")
    # Clearing a container that already exited (a finished one-shot) interrupts
    # nothing, so it needs no two-step; what ran is reported back and audited.
    outcome: dict[str, Any] = {}
    if inst.state == "running":
        _require_confirm(st, actor, f"stop:{name}", x_confirm)
    else:
        try:
            outcome = {k: v for k, v in engine.inspect_state(name).items() if k == "exit_code"}
        except engine.EngineError:
            outcome = {}
    try:
        engine.stop(name)
    except engine.EngineError as exc:
        audit.record(st.audit_db, actor.name, f"stop:{name}", {}, f"error: {exc}")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    audit.record(st.audit_db, actor.name, f"stop:{name}", {"was": inst.state, **outcome}, "ok")
    return {"profile": name, "stopped": True, "was": inst.state, **outcome}


# --- spike file staging (/data/spikes/<spike>/) ------------------------------


def _spike_root(st: Settings, spike: str, *, create: bool = False) -> Any:
    try:
        return spikes.spike_root(st.spikes_dir, spike, create=create)
    except spikes.SpikePathError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _spike_path(root: Any, rel: str) -> Any:
    try:
        return spikes.resolve(root, rel)
    except spikes.SpikePathError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/spikes/{spike}/files")
def list_spike_files(
    request: Request, spike: str, _actor: OperateActor, path: str | None = None
) -> dict[str, Any]:
    st = _settings(request)
    root = _spike_root(st, spike)
    if not root.is_dir():
        raise HTTPException(status_code=404, detail=f"no such spike: {spike}")
    try:
        files, truncated = spikes.listing(root, path)
    except spikes.SpikePathError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"spike": spike, "files": files, "truncated": truncated}


@router.put("/spikes/{spike}/file")
async def put_spike_file(
    request: Request, spike: str, path: str, actor: OperateActor
) -> dict[str, Any]:
    """Receive one file into the spike directory (``gdr put``).

    ``Content-Length`` is required: the size cap and the disk-headroom check
    (same factor as downloads) both have to be answered BEFORE the first byte is
    written. The body is then measured as it arrives — a lying header cannot
    smuggle more than it declared. Replacing an existing file is allowed and
    audited as such; the write is atomic (``.lm-part`` then rename).
    """
    st = _settings(request)
    guard_unpinned(st)
    action = f"spike-put:{spike}/{path}"
    declared = request.headers.get("content-length")
    if declared is None or not declared.isdigit():
        raise HTTPException(status_code=411, detail="Content-Length required")
    size = int(declared)

    def refuse(code: int, why: str) -> HTTPException:
        audit.record(st.audit_db, actor.name, action, {"declared_bytes": size}, f"refused: {why}")
        return HTTPException(status_code=code, detail=why)

    if size > st.spike_max_file_bytes:
        raise refuse(413, f"{size} bytes exceeds the {st.spike_max_file_bytes}-byte cap")
    root = _spike_root(st, spike, create=True)
    target = _spike_path(root, path)
    if target.exists() and not target.is_file():
        raise refuse(422, "target exists and is not a regular file")
    free = shutil.disk_usage(root).free
    if free < int(size * st.disk_headroom):
        raise refuse(
            507,
            f"needs {int(size * st.disk_headroom)} bytes (size x{st.disk_headroom}), {free} free",
        )
    replaced = target.exists()
    try:
        writer = spikes.AtomicWriter(target, st.spike_max_file_bytes)
    except OSError as exc:  # O_NOFOLLOW on a planted symlink, or an unwritable dir
        raise refuse(422, f"cannot write there: {exc.strerror}") from exc
    try:
        async for chunk in request.stream():
            writer.write(chunk)
        if writer.size != size:
            raise spikes.SpikePathError(f"body was {writer.size} bytes, header said {size}")
        # Re-check after the write: the tree is mounted read-write into batch
        # containers, which could have swapped a directory for a link meanwhile.
        _spike_path(root, path)
        done, digest = writer.commit()
    except spikes.SpikePathError as exc:
        writer.abort()
        raise refuse(413 if "cap" in str(exc) else 422, str(exc)) from exc
    except BaseException:
        writer.abort()
        raise
    audit.record(
        st.audit_db,
        actor.name,
        action,
        {"size_bytes": done, "sha256": digest, "replaced": replaced},
        "ok",
    )
    return {
        "spike": spike,
        "path": path,
        "size_bytes": done,
        "sha256": digest,
        "replaced": replaced,
    }


@router.get("/spikes/{spike}/file")
def get_spike_file(request: Request, spike: str, path: str, actor: OperateActor) -> FileResponse:
    """Serve one file out of the spike directory (``gdr get``).

    The sha256 is measured here and sent as ``X-Content-SHA256`` so the client can
    prove what it received; the same value goes in the audit row.
    """
    st = _settings(request)
    action = f"spike-get:{spike}/{path}"
    root = _spike_root(st, spike)
    target = _spike_path(root, path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"no such file: {spike}/{path}")
    size = target.stat().st_size
    if size > st.spike_max_file_bytes:
        audit.record(st.audit_db, actor.name, action, {"size_bytes": size}, "refused: too large")
        raise HTTPException(status_code=413, detail=f"{size} bytes exceeds the cap")
    digest = spikes.sha256_of(target)
    audit.record(st.audit_db, actor.name, action, {"size_bytes": size, "sha256": digest}, "ok")
    return FileResponse(
        target, media_type="application/octet-stream", headers={"X-Content-SHA256": digest}
    )
