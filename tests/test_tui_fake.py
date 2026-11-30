# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""A fake dispatcher for the terminal board's tests, and the helpers around it.

It answers in the live API's shapes, plus the optional server features.
``modern=False`` is the server as it is without them. Synthetic data only; no
socket is opened (``httpx.MockTransport``).
"""

import asyncio
import copy
import json
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from gpudrome.tui.app import TopApp
from gpudrome.tui.board import BoardScreen
from gpudrome.tui.config import Server

ZONE = ZoneInfo("Europe/Prague")
NOW = datetime(2026, 11, 30, 12, 20, tzinfo=ZONE).timestamp()
URL = "https://gpu-box.example:8443"
TOKEN_FILE = "~/.config/gpudrome/token"  # noqa: S105 — a path
TOKENS = {
    "admin-secret": ("alice", ["admin", "operate", "jobs", "read"]),
    "read-secret": ("board", ["read"]),
    "jobs-secret": ("research", ["jobs", "read"]),
}
ERROR_ADMIN = {"detail": "scope 'admin' required"}


def job(job_id: str, kind: str, state: str, priority: int, **more: Any) -> dict[str, Any]:
    classes = ["transcription", "interactive", "scheduled", "adhoc", "bulk"]
    base: dict[str, Any] = {
        "id": job_id,
        "owner": "project-a",
        "type": kind,
        "state": state,
        "wait_reason": None,
        "class": classes[priority],
        "priority": priority,
        "sharing": "shareable",
        "sealed": False,
        "privacy": "standard",
        "ref": None,
        "items": {"total": 100, "ok": 0, "failed": 0, "claimed": 0},
        "pin": {"profile": "chat-p4"},
        "windows": [],
        "slots": None,
        "yield_reason": None,
        "created_at": NOW - 3600,
        "finished_at": None,
        "predicted_finish": {"parallel": NOW + 5400, "serial": NOW + 9000},
        "bump": None,
        "description": None,
        "position": None,
        "rate": None,
        "eta": None,
        "eta_basis": None,
    }
    return base | more


def default_jobs() -> list[dict[str, Any]]:
    return [
        job(
            "j-tune",
            "prompt-tune",
            "running",
            3,
            owner="research",
            items={"total": 1700, "ok": 612, "failed": 0, "claimed": 3},
            slots=2,
            description="Prompt search over synthetic samples",
            rate={"tok_s": 61.0, "items_per_h": 540.0, "sample_items": 40},
            eta=NOW + 7260,
            eta_basis="own-rate",
        ),
        job(
            "j-extract",
            "doc-extract",
            "running",
            4,
            owner="docs",
            privacy="counters-only",
            items={"total": 800, "ok": 200, "failed": 2, "claimed": 1},
            slots=1,
            rate={"tok_s": 22.0, "items_per_h": 410.0, "sample_items": 30},
            eta=NOW + 5300,
        ),
        job(
            "j-weekly",
            "link-check",
            "queued",
            2,
            owner="web",
            wait_reason="no-free-slot",
            position=1,
            description="Monday check of published links",
        ),
        job(
            "j-eval",
            "model-eval",
            "queued",
            3,
            owner="eval",
            wait_reason="no-free-slot",
            position=2,
        ),
        job(
            "j-reader",
            "page-reader",
            "queued",
            4,
            owner="archive",
            wait_reason="no-free-slot",
            position=3,
            sealed=True,
        ),
        job(
            "j-night",
            "ocr-batch",
            "queued",
            4,
            owner="archive",
            wait_reason="outside-window",
            position=4,
            windows=[
                {"days": [0, 1, 2, 3, 4], "start": "23:15", "end": "06:00", "tz": "Europe/Prague"}
            ],
        ),
    ]


class Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk
            await asyncio.sleep(0)


class FakeServer:
    def __init__(self, modern: bool = True) -> None:
        self.modern = modern
        self.jobs = default_jobs()
        self.pinned = False
        self.down: set[str] = set()  # paths that fail as if the network did
        self.requests: list[httpx.Request] = []
        self.events: list[int] = [1, 2]
        self.kinds: dict[int, str] = {}  # an event that is not a commit
        self.warnings: list[str] = []
        self.live = {"interactive": (1, 2), "bulk": (2, 0)}
        self.history_gap = (300, 380)  # seconds ago with no answer from the GPU

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def find(self, job_id: str) -> dict[str, Any] | None:
        return next((j for j in self.jobs if j["id"] == job_id), None)

    def changes(self) -> list[tuple[str, str, Any]]:
        """Every request that could change something."""
        return [
            (r.method, r.url.path, json.loads(r.content) if r.content else None)
            for r in self.requests
            if r.method != "GET"
        ]

    def handle(self, request: httpx.Request) -> httpx.Response:  # noqa: PLR0911 — a router
        self.requests.append(request)
        path = request.url.path
        if path in self.down or "*" in self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if path == "/healthz":
            return httpx.Response(200, json={"status": "ok", "rev": "abc1234"})
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        if token not in TOKENS:
            return httpx.Response(403, json={"detail": "unknown token"})
        name, scopes = TOKENS[token]
        if path == "/dispatch/metrics":
            assert request.url.port == 10443, "the metrics live on the proxy's front"
            return httpx.Response(200, json=self.metrics())
        if path == "/api/telemetry":
            return httpx.Response(200, json=self.telemetry())
        if path == "/api/gpu/queue":
            return httpx.Response(200, json=self.queue())
        if path == "/api/gpu/events":
            return self.stream(request)
        if self.modern and path == "/api/whoami":
            return httpx.Response(200, json={"name": name, "scopes": scopes})
        if self.modern and path == "/api/gpu/history/telemetry":
            since = float(request.url.params.get("since", 0))
            return httpx.Response(200, json=self.history(since))
        if self.modern and path.endswith("/bump"):
            if "admin" not in scopes:
                return httpx.Response(403, json=ERROR_ADMIN)
            return self.bump(request, path.split("/")[-2], name)
        return httpx.Response(404, json={"detail": "Not Found"})

    def bump(self, request: httpx.Request, job_id: str, who: str) -> httpx.Response:
        found = self.find(job_id)
        if self.pinned:
            # The manager's own pinned guard, not a job-lane error.
            detail = {"pinned": {"pinned": True}, "hint": "box is pinned (demo mode)"}
            return httpx.Response(423, json={"detail": detail})
        if found is None:
            return _refuse(404, "no-such-job", "")
        if request.method == "DELETE":
            found["bump"] = None
        else:
            body = json.loads(request.content or b"{}")
            assert set(body) <= {"why", "cap_s"}
            if "why" in body and found["privacy"] == "counters-only":
                return _refuse(422, "why-refused-for-counters-only", "")
            found["bump"] = {
                "by": who,
                "at": NOW,
                "until": NOW + 43200,
                "cap_s": 43200,
                "why": body.get("why"),
            }
            if found["position"] is not None:
                waiting = sorted(
                    (j for j in self.jobs if j["position"] is not None),
                    key=lambda j: (j is not found, j["position"]),
                )
                for position, entry in enumerate(waiting, 1):
                    entry["position"] = position
        return httpx.Response(200, json=found)

    def queue(self) -> dict[str, Any]:
        jobs = copy.deepcopy(self.jobs)
        if not self.modern:
            for entry in jobs:
                for key in ("bump", "description", "position", "rate", "eta", "eta_basis"):
                    del entry[key]
        return {
            "mode": "parallel",
            "effective_mode": "parallel",
            "slots": 4,
            "reserved_interactive_slots": 1,
            "pinned": self.pinned,
            "request_lane": None,
            "jobs": jobs,
        }

    def metrics(self) -> dict[str, Any]:
        classes = {}
        for priority, name in enumerate(
            ["transcription", "interactive", "scheduled", "adhoc", "bulk"]
        ):
            active, waiting = self.live.get(name, (0, 0))
            classes[name] = {
                "priority": priority,
                "waiting": waiting,
                "active": active,
                "wait_p95_s": 1.25 if waiting else None,
            }
        return {"slots": 4, "ledger_errors": 0, "classes": classes}

    def _gpu(self, util: float, temp: float, power: float) -> dict[str, Any]:
        return {
            "name": "NVIDIA GeForce RTX 3090",
            "memory_total_mib": 24576,
            "memory_used_mib": 21925,
            "utilization_pct": util,
            "temperature_c": temp,
            "power_draw_w": power,
            "power_limit_w": 300.0,
            "power_max_limit_w": 350.0,
        }

    def telemetry(self) -> dict[str, Any]:
        return {"gpu": [self._gpu(94, 71, 287.0)], "warnings": list(self.warnings)}

    def history(self, since: float) -> dict[str, Any]:
        samples = []
        first, last = self.history_gap
        for ago in range(1800, -1, -5):
            ts = NOW - ago
            if ts <= since:
                continue
            wave = (ago // 60) % 7
            gpus = [self._gpu(40 + 9 * wave, 55 + 3 * wave, 150 + 22.0 * wave)]
            samples.append({"ts": ts, "gpus": None if first < ago < last else gpus})
        return {"now": NOW, "interval_s": 5.0, "capacity": 720, "samples": samples}

    def stream(self, request: httpx.Request) -> httpx.Response:
        after = int(request.url.params["after"])
        rows = [
            {
                "id": i,
                "event": self.kinds.get(i, "commit"),
                "job_id": "j-eval",
                "actor": "alice" if i in self.kinds else None,
            }
            for i in self.events
            if i > after
        ]
        text = "retry: 1000\n\n" + "".join(
            f"id: {row['id']}\nevent: {row['event']}\ndata: {json.dumps(row)}\n\n" for row in rows
        )
        raw = text.encode()
        # Cut mid-line: the client must put rows together again.
        return httpx.Response(200, stream=Stream([raw[i : i + 7] for i in range(0, len(raw), 7)]))


def _refuse(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway home with one token file per kind of token."""
    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / ".config" / "gpudrome"
    folder.mkdir(parents=True)
    (folder / "token").write_text("admin-secret\n")
    (folder / "read").write_text("read-secret\n")
    (folder / "bad").write_text("no-such-secret\n")
    return tmp_path


def server(token_file: str = TOKEN_FILE) -> Server:
    return Server("box", URL, token_file)


def make_app(
    fake: FakeServer, target: Server | None = None, *, live: bool = False, **more: Any
) -> TopApp:
    return TopApp(
        "gdr",
        target,
        transport=fake.transport,
        clock=lambda: NOW,
        zone=ZONE,
        live=live,
        **more,
    )


async def settle(pilot: Any) -> None:
    """Until the screen has nothing left to do."""
    for _ in range(3):
        await pilot.pause()
        if not pilot.app.live:
            await pilot.app.workers.wait_for_complete()
    await pilot.pause()


async def board_ready(pilot: Any) -> BoardScreen:
    """The board of a connected app, with one answer from every feed shown."""
    await settle(pilot)
    screen = pilot.app.screen
    assert isinstance(screen, BoardScreen), screen
    await screen.refresh_data()
    await settle(pilot)
    return screen


def test_the_fake_answers_in_the_old_shape_too() -> None:
    old = FakeServer(modern=False).queue()["jobs"][0]
    assert "position" not in old
    assert "predicted_finish" in old
