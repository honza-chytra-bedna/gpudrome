# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""``/api/gpu``: the job lane's HTTP surface, on the manager (§4.9).

Control plane only: an item's data and the model's answers never pass through
here, so restarting the manager interrupts no request. ``/api/jobs`` is taken by
downloads, hence the prefix.

Item ids travel in bodies, never in URLs (access logs print URLs), and a
rejected body is answered with where it was wrong, never with what it said.

Owner and admin calls are audited in the audit ledger; worker calls (lease,
claim, commit, heartbeat) are recorded in the job lane's own ledger, which a
heartbeat every few seconds would otherwise drown.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from gpudrome import audit, engine

# The catalog is built one way on this box; the job lane pins what it says.
from gpudrome.api import _catalog, guard_unpinned
from gpudrome.auth import Actor, Scope, require_scope
from gpudrome.joblane.service import JobLane, JobLaneError
from gpudrome.joblane.spec import REF_PATTERN, Description, Mode, Submission

# An event stream ends after this long and the client reconnects with
# ``Last-Event-ID``: an endless response would hold up a manager restart.
STREAM_MAX_S = 25.0
STREAM_POLL_S = 1.0

ReadActor = Annotated[Actor, Depends(require_scope(Scope.READ))]
JobsActor = Annotated[Actor, Depends(require_scope(Scope.JOBS))]
AdminActor = Annotated[Actor, Depends(require_scope(Scope.ADMIN))]


class _QuietRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def quiet(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                # Error types and known field names only: both the input and an
                # unknown field's name are the caller's text.
                known = {"body", "query", "header", "path"} | _FIELDS
                errors = [
                    {
                        "type": e["type"],
                        "loc": [p if isinstance(p, int) or p in known else "?" for p in e["loc"]],
                    }
                    for e in exc.errors()
                ]
                return JSONResponse(
                    {"detail": {"code": "invalid-request", "errors": errors}}, status_code=422
                )
            except JobLaneError as exc:
                detail = {"code": exc.code, "message": exc.detail}
                return JSONResponse({"detail": detail}, status_code=exc.status)

        return quiet


router = APIRouter(prefix="/api/gpu", route_class=_QuietRoute)


class ItemBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: str = Field(min_length=1, max_length=512)


class CommitBody(ItemBody):
    ok: bool = True
    tokens_in: int | None = Field(default=None, ge=0)
    tokens_out: int | None = Field(default=None, ge=0)


class FinishBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    failed: bool = False


class ModeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Mode


class BumpBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cap_s: float | None = Field(default=None, gt=0)
    # A slug, not a sentence: it goes into the append-only ledger.
    why: str | None = Field(default=None, pattern=REF_PATTERN)


class DescriptionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Required: null erases, and a body that forgot the field must not.
    description: Description | None


_FIELDS = {
    name
    for model in (Submission, CommitBody, FinishBody, ModeBody, BumpBody, DescriptionBody)
    for key, field in model.model_fields.items()
    for name in (key, field.alias or key)
}


def _lane(request: Request) -> JobLane:
    return request.app.state.joblane  # type: ignore[no-any-return]


@router.post("/jobs", status_code=201)
def submit(request: Request, body: Submission, actor: JobsActor) -> dict[str, Any]:
    lane = _lane(request)
    st = lane.settings
    guard_unpinned(st)

    def resolve(profile: str) -> engine.ServiceSpec | None:
        entry = _catalog(st).get(profile)
        return None if entry is None else entry.spec

    try:
        job = lane.submit(actor.name, body, resolve)
    except JobLaneError as exc:
        audit.record(st.audit_db, actor.name, "gpu:submit", {}, f"refused: {exc.code}")
        raise
    audit.record(
        st.audit_db,
        actor.name,
        "gpu:submit",
        {k: job[k] for k in ("id", "type", "class", "sharing", "sealed", "privacy")},
        "ok",
    )
    return job


@router.get("/jobs/{job_id}")
def get_job(request: Request, job_id: str, _actor: ReadActor) -> dict[str, Any]:
    return _lane(request).job(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel(request: Request, job_id: str, actor: JobsActor) -> dict[str, Any]:
    lane = _lane(request)
    st = lane.settings
    try:
        job = lane.cancel(actor.name, job_id, admin=actor.grants(Scope.ADMIN))
    except JobLaneError as exc:
        # The id is a path the caller chose; it is recorded only once it matched.
        audit.record(st.audit_db, actor.name, "gpu:cancel", {}, f"refused: {exc.code}")
        raise
    audit.record(st.audit_db, actor.name, "gpu:cancel", {"id": job["id"]}, "ok")
    return job


@router.put("/jobs/{job_id}/description")
def describe(
    request: Request, job_id: str, body: DescriptionBody, actor: JobsActor
) -> dict[str, Any]:
    lane = _lane(request)
    st = lane.settings
    # Erasing is always allowed: pinned mode is no reason to keep text.
    if body.description is not None:
        guard_unpinned(st)
    try:
        job = lane.describe(actor.name, job_id, body.description, admin=actor.grants(Scope.ADMIN))
    except JobLaneError as exc:
        audit.record(st.audit_db, actor.name, "gpu:describe", {}, f"refused: {exc.code}")
        raise
    # The text itself never goes into a ledger.
    params = {"id": job["id"], "erased": body.description is None}
    audit.record(st.audit_db, actor.name, "gpu:describe", params, "ok")
    return job


@router.post("/jobs/{job_id}/bump")
def bump(
    request: Request, job_id: str, actor: AdminActor, body: BumpBody | None = None
) -> dict[str, Any]:
    lane = _lane(request)
    st = lane.settings
    guard_unpinned(st)
    asked = body or BumpBody()
    try:
        job = lane.bump(actor.name, job_id, cap_s=asked.cap_s, why=asked.why)
    except JobLaneError as exc:
        audit.record(st.audit_db, actor.name, "gpu:bump", {}, f"refused: {exc.code}")
        raise
    params = {k: job["bump"][k] for k in ("cap_s", "until", "why")} if job["bump"] else {}
    audit.record(st.audit_db, actor.name, "gpu:bump", {"id": job["id"], **params}, "ok")
    return job


@router.delete("/jobs/{job_id}/bump")
def unbump(request: Request, job_id: str, actor: AdminActor) -> dict[str, Any]:
    lane = _lane(request)
    st = lane.settings
    guard_unpinned(st)
    try:
        job = lane.unbump(actor.name, job_id)
    except JobLaneError as exc:
        audit.record(st.audit_db, actor.name, "gpu:unbump", {}, f"refused: {exc.code}")
        raise
    audit.record(st.audit_db, actor.name, "gpu:unbump", {"id": job["id"]}, "ok")
    return job


@router.post("/jobs/{job_id}/lease")
def lease(request: Request, job_id: str, actor: JobsActor) -> dict[str, Any]:
    guard_unpinned(_lane(request).settings)
    return _lane(request).lease(actor.name, job_id)


@router.post("/leases/{lease_id}/heartbeat")
def heartbeat(request: Request, lease_id: str, actor: JobsActor) -> dict[str, Any]:
    return _lane(request).heartbeat(actor.name, lease_id)


@router.get("/leases/{lease_id}/should-yield")
def should_yield(request: Request, lease_id: str, actor: JobsActor) -> dict[str, Any]:
    return _lane(request).should_yield(actor.name, lease_id)


@router.post("/leases/{lease_id}/claim")
def claim(request: Request, lease_id: str, body: ItemBody, actor: JobsActor) -> dict[str, Any]:
    return _lane(request).claim(actor.name, lease_id, body.item)


@router.post("/leases/{lease_id}/commit")
def commit(request: Request, lease_id: str, body: CommitBody, actor: JobsActor) -> dict[str, Any]:
    return _lane(request).commit(
        actor.name,
        lease_id,
        body.item,
        ok=body.ok,
        tokens_in=body.tokens_in,
        tokens_out=body.tokens_out,
    )


@router.post("/leases/{lease_id}/release")
def release(request: Request, lease_id: str, actor: JobsActor) -> dict[str, Any]:
    return _lane(request).release(actor.name, lease_id)


@router.post("/leases/{lease_id}/done")
def done(request: Request, lease_id: str, body: FinishBody, actor: JobsActor) -> dict[str, Any]:
    return _lane(request).finish(actor.name, lease_id, failed=body.failed)


@router.get("/queue")
def queue(request: Request, _actor: ReadActor) -> dict[str, Any]:
    return _lane(request).queue()


@router.get("/history")
def history(request: Request, _actor: ReadActor) -> dict[str, Any]:
    return _lane(request).history()


@router.get("/job-types")
def job_types(request: Request, _actor: ReadActor) -> dict[str, Any]:
    return _lane(request).types.current().model_dump(mode="json", by_alias=True)


@router.put("/mode")
def set_mode(request: Request, body: ModeBody, actor: AdminActor) -> dict[str, str]:
    lane = _lane(request)
    st = lane.settings
    guard_unpinned(st)
    result = lane.set_mode(body.mode)
    audit.record(st.audit_db, actor.name, "gpu:mode", result, "ok")
    return result


async def _stream(lane: JobLane, after: int, follow: bool) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    end = loop.time() + STREAM_MAX_S
    # How soon the client should come back once this response ends.
    yield f"retry: {int(STREAM_POLL_S * 1000)}\n\n"
    while True:
        rows = await asyncio.to_thread(lane.events, after)
        for row in rows:
            after = row["id"]
            yield f"id: {row['id']}\nevent: {row['event']}\ndata: {json.dumps(row)}\n\n"
        if not follow and not rows:
            return
        if follow:
            if loop.time() >= end:
                return
            await asyncio.sleep(STREAM_POLL_S)


@router.get("/events")
def events(
    request: Request,
    _actor: ReadActor,
    after: int = 0,
    follow: bool = True,
    last_event_id: Annotated[int | None, Header()] = None,
) -> StreamingResponse:
    start = after if last_event_id is None else last_event_id
    return StreamingResponse(_stream(_lane(request), start, follow), media_type="text/event-stream")
