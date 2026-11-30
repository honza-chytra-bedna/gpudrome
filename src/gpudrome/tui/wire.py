# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Everything that knows the API's shape: paths, request bodies, response parsing.

Every server has ``/healthz``, ``/api/gpu/queue``, ``/api/gpu/events``,
``/api/telemetry`` and the proxy's ``/dispatch/metrics``.

Newer ones, marked ``optional`` below, add whoami, bump / un-bump, GPU history,
and the per-job ``description``, ``position``, ``rate``, ``eta`` and ``bump``
fields. Every one of them is optional to the client: against a server without it
the board still works and says what it does not know.

Every string from the server passes ``_text``: a job description is somebody
else's free text on its way into a terminal.
"""

import re
from typing import Any
from urllib.parse import quote

from gpudrome.tui.model import (
    Bump,
    ClassTraffic,
    Event,
    Gpu,
    Job,
    Queue,
    Sample,
    Telemetry,
    Traffic,
    Window,
)

HEALTH = "/healthz"
QUEUE = "/api/gpu/queue"
EVENTS = "/api/gpu/events"
TELEMETRY = "/api/telemetry"
METRICS = "/dispatch/metrics"  # on the proxy's own front
WHOAMI = "/api/whoami"  # optional
GPU_HISTORY = "/api/gpu/history/telemetry"  # optional
MAX_TEXT = 300
MAX_NUMBER = 1e11
# Why a job was bumped goes into the append-only ledger, so it is a slug.
WHY = re.compile(r"[A-Za-z0-9._/#-]{1,80}")


def bump_path(job_id: str) -> str:
    """POST bumps, DELETE un-bumps (optional)."""
    return f"/api/gpu/jobs/{quote(job_id, safe='')}/bump"


def bump_body(why: str) -> dict[str, str]:
    """Optional. The server records who and when; why is optional. No ``cap_s``: the
    box's own cap applies."""
    return {"why": why} if why else {}


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    # No control characters: an escape sequence must not reach the terminal.
    clean = "".join(c if c.isprintable() else " " for c in value[:MAX_TEXT]).strip()
    return clean or None


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    # Nothing the board shows is this large, and a time beyond it cannot be drawn.
    return float(value) if abs(value) < MAX_NUMBER else None


def _int(value: Any) -> int | None:
    number = _num(value)
    return None if number is None else int(number)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def scopes(body: Any) -> frozenset[str]:
    return frozenset(s for s in _list(_dict(body).get("scopes")) if isinstance(s, str))


def token_name(body: Any) -> str | None:
    return _text(_dict(body).get("name"))


def event(body: Any) -> Event | None:
    """Newer servers add ``actor`` and the kinds ``bump``, ``unbump``, ``bump-expired``."""
    e = _dict(body)
    event_id = e.get("id")
    if not isinstance(event_id, int):
        return None
    return Event(
        event_id, _text(e.get("event")) or "?", _text(e.get("job_id")), _text(e.get("actor"))
    )


def _window(raw: Any) -> Window | None:
    w = _dict(raw)
    days = tuple(d for d in _list(w.get("days")) if isinstance(d, int) and 0 <= d <= 6)  # noqa: PLR2004 — weekdays
    start, end, tz = _text(w.get("start")), _text(w.get("end")), _text(w.get("tz"))
    if not days or start is None or end is None:
        return None
    return Window(days, start, end, tz or "Europe/Prague")


def _bump(raw: Any) -> Bump | None:
    if not isinstance(raw, dict):
        return None
    return Bump(
        by=_text(raw.get("by")),
        at=_num(raw.get("at")),
        until=_num(raw.get("until")),
        why=_text(raw.get("why")),
    )


def job(raw: Any, mode: str) -> Job:
    j = _dict(raw)
    job_id, state = _text(j.get("id")), _text(j.get("state"))
    if job_id is None or state is None:
        raise ValueError("a job without an id or a state")
    items, rate = _dict(j.get("items")), _dict(j.get("rate"))
    counters = j.get("privacy") == "counters-only"
    priority = _int(j.get("priority"))
    # The server's own ETA (optional) wins, its "unknown" included; a server without
    # the field still predicts a finish per mode.
    eta = _num(j["eta"] if "eta" in j else _dict(j.get("predicted_finish")).get(mode))
    return Job(
        id=job_id,
        owner=_text(j.get("owner")) or "?",
        type=_text(j.get("type")) or "?",
        state=state,
        cls=_text(j.get("class")) or "?",
        priority=99 if priority is None else priority,
        wait_reason=_text(j.get("wait_reason")),
        exclusive=j.get("sharing") == "exclusive",
        sealed=j.get("sealed") is True,
        counters_only=counters,
        # §4.9: a counters-only job shows no free text, whatever a server sends.
        ref=None if counters else _text(j.get("ref")),
        description=None if counters else _text(j.get("description")),
        total=_int(items.get("total")),
        ok=_int(items.get("ok")) or 0,
        failed=_int(items.get("failed")) or 0,
        claimed=_int(items.get("claimed")) or 0,
        profile=_text(_dict(j.get("pin")).get("profile")),
        slots=_int(j.get("slots")),
        yield_reason=_text(j.get("yield_reason")),
        windows=tuple(w for raw_w in _list(j.get("windows")) if (w := _window(raw_w))),
        created_at=_num(j.get("created_at")) or 0.0,
        finished_at=_num(j.get("finished_at")),
        eta=eta,
        position=_int(j.get("position")),
        items_per_h=_num(rate.get("items_per_h")),
        tok_s=_num(rate.get("tok_s")),
        bump=_bump(j.get("bump")),
    )


def queue(body: Any) -> Queue:
    q = _dict(body)
    if not isinstance(q.get("jobs"), list):
        raise ValueError("no job list")
    mode = _text(q.get("effective_mode")) or "parallel"
    return Queue(
        jobs=tuple(job(raw, mode) for raw in q["jobs"]),
        effective_mode=mode,
        slots=_int(q.get("slots")),
        reserved=_int(q.get("reserved_interactive_slots")),
        pinned=bool(q.get("pinned")),
    )


def _gpu(raw: Any, fallback: Gpu | None = None) -> Gpu:
    g = _dict(raw)
    base = fallback or Gpu()
    return Gpu(
        name=_text(g.get("name")) or base.name,
        util=_num(g.get("utilization_pct")),
        temp=_num(g.get("temperature_c")),
        power=_num(g.get("power_draw_w")),
        power_max=_num(g.get("power_max_limit_w")) or base.power_max,
        mem_used_mib=_num(g.get("memory_used_mib")),
        mem_total_mib=_num(g.get("memory_total_mib")) or base.mem_total_mib,
    )


def telemetry(body: Any) -> Telemetry:
    t = _dict(body)
    if "gpu" not in t:
        raise ValueError("no gpu section")
    gpus = t["gpu"]
    return Telemetry(
        gpus=tuple(_gpu(g) for g in gpus) if isinstance(gpus, list) else None,
        warnings=tuple(w for raw in _list(t.get("warnings")) if (w := _text(raw))),
    )


def history(body: Any) -> tuple[float, tuple[Sample, ...]]:
    """``(interval_s, samples)``, oldest first."""
    h = _dict(body)
    raw = h.get("samples")
    if not isinstance(raw, list):
        raise ValueError("no samples")
    samples = []
    for entry in raw:
        s = _dict(entry)
        ts, gpus = _num(s.get("ts")), s.get("gpus")
        if ts is not None:
            found = tuple(_gpu(g) for g in gpus) if isinstance(gpus, list) else None
            samples.append(Sample(ts, found))
    step = _num(h.get("interval_s"))
    return step if step and step > 0 else 5.0, tuple(sorted(samples, key=lambda s: s.ts))


def traffic(body: Any) -> Traffic:
    t = _dict(body)
    if not isinstance(t.get("classes"), dict):
        raise ValueError("no classes")
    classes = []
    for name, raw in t["classes"].items():
        c = _dict(raw)
        classes.append(
            ClassTraffic(
                name=_text(name) or "?",
                priority=_int(c.get("priority")),
                active=_int(c.get("active")) or 0,
                waiting=_int(c.get("waiting")) or 0,
                wait_p95_s=_num(c.get("wait_p95_s")),
            )
        )
    return Traffic(tuple(classes), _int(t.get("ledger_errors")) or 0)
