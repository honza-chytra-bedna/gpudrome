# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The request lane over real sockets: a stub llama-server, the proxy under
uvicorn, and an ordinary HTTP client. Nothing here reaches a real engine; every
prompt and answer is synthetic."""

import asyncio
import gzip
import hashlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
import uvicorn

from gpudrome.dispatch import ledger
from gpudrome.proxy import RequestProxy, create_proxy, server_config
from gpudrome.settings import Settings
from tests.conftest import READ_TOKEN, auth

CHAT = "/v1/chat/completions"
GZIPPED = gzip.compress(b'{"answer": "synthetic gzip answer"}', mtime=0)
PLAIN = b'{"id":"synthetic",  "choices":[{"text":"synthetic answer \xc4\x8d"}]}\n'
CHUNKS = [b'data: {"delta":"syn"}\n\n', b'data: {"delta":"thetic"}\n\n', b"data: [DONE]\n\n"]
WAIT_S = 10.0
# Mapped to P0 in every Lane config, so it may ask for any class.
TRUSTED_TOKEN = "synthetic-interactive-token"  # noqa: S105 — test fixture, not a credential


class StubEngine:
    """A llama-server stand-in. ``x-stub-*`` request headers script each answer;
    a held request waits until the test releases its id."""

    def __init__(self) -> None:
        self.slots = 1
        self.arrived: list[str] = []
        self.requests: dict[str, dict[str, Any]] = {}
        self.hung_up: list[str] = []
        self._gates: dict[str, threading.Event] = {}
        self._open = False

    def gate(self, tag: str) -> threading.Event:
        return self._gates.setdefault(tag, threading.Event())

    def release(self, tag: str) -> None:
        self.gate(tag).set()

    def release_all(self) -> None:
        self._open = True

    async def _hold(self, tag: str) -> None:
        while not (self._open or self.gate(tag).is_set()):
            await asyncio.sleep(0.005)

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            return
        headers = {k.decode(): v.decode("latin-1") for k, v in scope["headers"]}
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        if scope["path"] == "/props":
            await _send_all(send, 200, json.dumps({"total_slots": self.slots}).encode())
            return
        tag = headers.get("x-stub-id", scope["path"])
        self.arrived.append(tag)
        self.requests[tag] = {
            "path": scope["path"],
            "query": scope["query_string"],
            "headers": scope["headers"],
            "body": body,
        }
        work = asyncio.ensure_future(self._answer(tag, headers, send))
        gone = asyncio.ensure_future(receive())
        await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
        if work.done():
            gone.cancel()
            work.result()
        else:
            self.hung_up.append(tag)
            work.cancel()

    async def _answer(
        self,
        tag: str,
        headers: dict[str, str],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        mode = headers.get("x-stub-mode", "plain")
        if "x-stub-hold" in headers:
            await self._hold(tag)
        await asyncio.sleep(float(headers.get("x-stub-delay", 0)))
        if mode in ("stream", "break"):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            for i, chunk in enumerate(CHUNKS):
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
                if i == 0:
                    await self._hold(f"{tag}-mid")
                    await asyncio.sleep(float(headers.get("x-stub-gap", 0)))
                    if mode == "break":
                        raise RuntimeError("stub engine died mid-answer")
            await send({"type": "http.response.body", "body": b""})
            return
        status = int(headers.get("x-stub-status", 200))
        payload, extra = PLAIN, [(b"x-engine-note", b"synthetic"), (b"server", b"stub-llama")]
        if mode == "gzip":
            payload, extra = GZIPPED, [(b"content-encoding", b"gzip")]
        if mode == "echo":
            payload = self.requests[tag]["body"]
            extra = [(b"x-engine-echo", payload[:64])]
        if mode == "cookie":
            extra = [(b"set-cookie", b"session=synthetic")]
        await _send_all(send, status, payload, extra)


async def _send_all(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    status: int,
    payload: bytes,
    extra: list[tuple[bytes, bytes]] | None = None,
) -> None:
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(payload)).encode()),
        *(extra or []),
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": payload})


@contextmanager
def serve(config: uvicorn.Config) -> Iterator[str]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    until(lambda: server.started)
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(5)
        server.force_exit = True
        thread.join(5)
        sock.close()


def until(condition: Callable[[], object], timeout: float = WAIT_S) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.005)


class Lane:
    """The stub engine, the proxy in front of it, and background clients."""

    def __init__(self, settings: Settings, engine: StubEngine, engine_url: str) -> None:
        self.settings = settings
        self.engine = engine
        self.engine_url = engine_url
        self.config_file = settings.dispatch_config_file
        self.db = settings.dispatch_db
        self.proxy: RequestProxy
        self.url = ""
        self.pool = ThreadPoolExecutor(max_workers=24)
        self.configure()

    def configure(self, **config: Any) -> None:
        trusted = {hashlib.sha256(TRUSTED_TOKEN.encode()).hexdigest(): "transcription"}
        config["tokens"] = {**trusted, **config.get("tokens", {})}
        self.config_file.write_text(json.dumps({"upstream_url": self.engine_url, **config}))

    def post(  # noqa: PLR0913 — one knob per thing a client can vary
        self,
        tag: str,
        cls: str | None = None,
        *,
        hold: bool = False,
        headers: dict[str, str] | None = None,
        content: bytes = b'{"messages":[{"role":"user","content":"synthetic prompt"}]}',
        path: str = CHAT,
        base: str | None = None,
    ) -> httpx.Response:
        sent = {"x-stub-id": tag, **(headers or {})}
        # A claim only counts from a mapped token; without one, no class is sent.
        if cls is not None:
            sent = {**auth(TRUSTED_TOKEN), **sent}
        if cls is not None:
            sent["X-Job-Class"] = cls
        if hold:
            sent["x-stub-hold"] = "1"
        with httpx.Client(timeout=30, trust_env=False) as client:
            return client.post((base or self.url) + path, headers=sent, content=content)

    def start(self, tag: str, cls: str | None = None, **kwargs: Any) -> "Future[httpx.Response]":
        return self.pool.submit(self.post, tag, cls, **kwargs)

    def metrics(self) -> dict[str, Any]:
        response = httpx.get(
            f"{self.url}/dispatch/metrics", headers=auth(READ_TOKEN), trust_env=False
        )
        response.raise_for_status()
        return dict(response.json())

    def row(self, cls: str) -> dict[str, Any]:
        return dict(self.metrics()["classes"][cls])

    def queued(self, cls: str, depth: int) -> None:
        until(lambda: self.proxy.scheduler.depth(cls) == depth)


@pytest.fixture
def lane(settings: Settings) -> Iterator[Lane]:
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
        # These tests are about queueing and forwarding on an open lane; the token
        # gate has its own (test_safe_defaults.py), whatever the install defaults to.
        rig.proxy = create_proxy(settings.model_copy(update={"proxy_require_token": False}))
        with serve(server_config(rig.proxy, "127.0.0.1", 0)) as url:
            rig.url = url
            try:
                yield rig
            finally:
                engine.release_all()
                rig.pool.shutdown(wait=True, cancel_futures=True)


def _raw(url: str, headers: dict[str, str]) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
    with (
        httpx.Client(timeout=30, trust_env=False) as client,
        client.stream("POST", url, headers=headers, content=b"{}") as response,
    ):
        body = b"".join(response.iter_raw())
        wire = sorted((k.lower(), v) for k, v in response.headers.raw)
        return response.status_code, wire, body


# -- byte-identical forwarding ------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        {},
        {"x-stub-mode": "gzip"},
        {"x-stub-mode": "stream"},
        {"x-stub-status": "400"},
        {"x-stub-status": "503"},
    ],
    ids=["plain", "gzip", "stream", "client-error", "engine-busy"],
)
def test_responses_are_forwarded_byte_for_byte(lane: Lane, script: dict[str, str]) -> None:
    lane.engine.release("same-mid")
    headers = {"x-stub-id": "same", **script}
    direct = _raw(lane.engine_url + CHAT, headers)
    through = _raw(lane.url + CHAT, headers)
    assert through == direct


def test_the_request_reaches_the_engine_unchanged(lane: Lane) -> None:
    body = bytes(range(256)) * 4096
    with httpx.Client(timeout=30, trust_env=False) as client:
        client.headers.clear()
        client.post(
            f"{lane.url}{CHAT}?a=1&b=%20x",
            headers={
                "x-stub-id": "seen",
                "x-job-class": "bulk",
                "authorization": "Bearer synthetic-client-key",
                "x-custom": "kept",
                "connection": "x-hop",
                "x-hop": "dropped",
            },
            content=body,
        )
    seen = lane.engine.requests["seen"]
    assert (seen["path"], seen["query"], seen["body"]) == (CHAT, b"a=1&b=%20x", body)
    names = {k for k, _ in seen["headers"]}
    assert names == {b"host", b"content-length", b"x-stub-id", b"authorization", b"x-custom"}
    assert dict(seen["headers"])[b"host"] == lane.engine_url.removeprefix("http://").encode()


def test_one_clients_cookie_never_rides_on_another_request(lane: Lane) -> None:
    lane.post("first", headers={"x-stub-mode": "cookie"})
    lane.post("second")
    assert b"cookie" not in {k for k, _ in lane.engine.requests["second"]["headers"]}


def test_streaming_passes_through_as_it_arrives(lane: Lane) -> None:
    with (
        httpx.Client(timeout=WAIT_S, trust_env=False) as client,
        client.stream(
            "POST", lane.url + CHAT, headers={"x-stub-id": "s", "x-stub-mode": "stream"}
        ) as response,
    ):
        chunks = response.iter_raw()
        # The engine is still holding the rest: a buffering proxy delivers nothing.
        first = next(chunks)
        assert first == CHUNKS[0]
        lane.engine.release("s-mid")
        assert first + b"".join(chunks) == b"".join(CHUNKS)


# -- admitted requests are never cut ------------------------------------------


def test_an_admitted_request_is_never_timed_out(lane: Lane) -> None:
    """A planted failure: any client timeout on the upstream call. The
    pauses outlast httpx's default of 5 s, before the headers and mid-stream,
    and the queued request behind them waits just as long."""
    lane.engine.slots = 2
    lane.configure(reserved_interactive_slots=0)
    slow_start = lane.start("slow-start", headers={"x-stub-delay": "5.6"})
    lane.engine.release("slow-middle-mid")
    slow_middle = lane.start("slow-middle", headers={"x-stub-mode": "stream", "x-stub-gap": "5.6"})
    until(lambda: len(lane.engine.arrived) == 2)
    behind = lane.start("behind")
    assert slow_start.result(30).content == PLAIN
    assert slow_middle.result(30).content == b"".join(CHUNKS)
    assert behind.result(30).status_code == 200
    assert lane.engine.hung_up == []
    assert lane.row("bulk")["failures"] == 0


def test_the_upstream_client_has_no_read_write_or_pool_timeout(lane: Lane) -> None:
    """A long timeout would slip past the behavioural test above."""
    timeout = lane.proxy.client().timeout
    assert (timeout.read, timeout.write, timeout.pool) == (None, None, None)


# -- admission order ----------------------------------------------------------


def test_a_p1_behind_a_full_p4_backlog_is_admitted_at_the_next_free_slot(lane: Lane) -> None:
    running = lane.start("bulk-0", "bulk", hold=True)
    until(lambda: lane.engine.arrived == ["bulk-0"])
    backlog = []
    for i in range(1, 9):
        backlog.append(lane.start(f"bulk-{i}", "bulk", hold=True))
        lane.queued("bulk", i)
    chat = lane.start("chat", "interactive", hold=True)
    lane.queued("interactive", 1)
    assert lane.engine.arrived == ["bulk-0"]

    lane.engine.release("bulk-0")
    until(lambda: len(lane.engine.arrived) == 2)
    assert lane.engine.arrived[1] == "chat"

    lane.engine.release_all()
    assert all(f.result(30).status_code == 200 for f in [running, chat, *backlog])
    assert lane.engine.arrived[2:] == [f"bulk-{i}" for i in range(1, 9)]


def test_a_batch_never_fills_the_reserved_slot(lane: Lane) -> None:
    lane.engine.slots = 4
    batch = [lane.start(f"bulk-{i}", "bulk", hold=True) for i in range(6)]
    until(lambda: len(lane.engine.arrived) == 3 and lane.proxy.scheduler.depth("bulk") == 3)
    chat = lane.start("chat", "interactive")
    assert chat.result(WAIT_S).status_code == 200
    assert len(lane.engine.arrived) == 4
    lane.engine.release_all()
    assert all(f.result(30).status_code == 200 for f in batch)


@pytest.mark.parametrize(
    ("engine_slots", "configured", "expected"),
    [(4, None, 4), (4, 2, 2), (1, 4, 1)],
    ids=["asks-the-engine", "config-narrows", "engine-caps"],
)
def test_slots_follow_the_running_engine(
    lane: Lane, engine_slots: int, configured: int | None, expected: int
) -> None:
    lane.engine.slots = engine_slots
    lane.configure(slots=configured)
    assert lane.metrics()["slots"] == expected


def test_a_mapped_token_picks_the_queue_and_everyone_else_is_bulk(lane: Lane) -> None:
    token = "synthetic-batch-token"  # noqa: S105 — test fixture, not a credential
    lane.configure(tokens={hashlib.sha256(token.encode()).hexdigest(): "scheduled"})
    lane.post("anonymous")
    lane.post("batch", headers=auth(token))
    lane.post("promoting", headers={**auth(token), "X-Job-Class": "interactive"})
    rows = lane.metrics()["classes"]
    assert (rows["bulk"]["admitted"], rows["scheduled"]["admitted"]) == (1, 2)
    assert rows["interactive"]["admitted"] == 0


@pytest.mark.parametrize(
    "claimed", ["transcription", "interactive", "scheduled", "adhoc", "chat-moderation"]
)
def test_an_unmapped_caller_lands_in_bulk_whatever_it_claims(lane: Lane, claimed: str) -> None:
    """The header alone buys neither a class nor the reserved slot."""
    lane.engine.slots = 2
    batch = lane.start("bulk-0", hold=True)
    until(lambda: lane.engine.arrived == ["bulk-0"])
    claim = lane.start("claim", headers={"X-Job-Class": claimed})
    lane.queued("bulk", 1)
    assert lane.engine.arrived == ["bulk-0"]
    lane.engine.release_all()
    assert claim.result(WAIT_S).status_code == 200
    batch.result(WAIT_S)
    assert lane.row("bulk")["admitted"] == 2
    assert [r["priority"] for r in ledger.tail(lane.db)] == [4, 4]


# -- hang-ups and refusals ----------------------------------------------------


def _hang_up_after_sending(lane: Lane, tag: str, cls: str, until_true: Callable[[], bool]) -> None:
    host, port = lane.url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as sock:
        sock.sendall(
            f"POST {CHAT} HTTP/1.1\r\nHost: x\r\nx-job-class: {cls}\r\nx-stub-id: {tag}\r\n"
            "x-stub-hold: 1\r\nContent-Length: 2\r\n\r\n{}".encode()
        )
        until(until_true)


def test_a_client_that_leaves_the_queue_never_reaches_the_engine(lane: Lane) -> None:
    running = lane.start("running", "bulk", hold=True)
    until(lambda: lane.engine.arrived == ["running"])
    _hang_up_after_sending(lane, "leaver", "bulk", lambda: lane.proxy.scheduler.depth("bulk") == 1)
    lane.queued("bulk", 0)
    lane.engine.release("running")
    running.result(WAIT_S)
    lane.post("next", "bulk")
    assert lane.engine.arrived == ["running", "next"]
    row = lane.row("bulk")
    assert (row["abandoned"], row["admitted"], row["client_aborts"]) == (1, 2, 0)


def test_a_client_hanging_up_mid_request_frees_its_slot(lane: Lane) -> None:
    _hang_up_after_sending(lane, "quitter", "bulk", lambda: "quitter" in lane.engine.arrived)
    until(lambda: lane.engine.hung_up == ["quitter"])
    assert lane.post("next", "bulk").status_code == 200
    row = lane.row("bulk")
    assert (row["client_aborts"], row["active"], row["failures"]) == (1, 0, 0)


def test_a_completed_request_is_not_counted_as_a_hang_up(lane: Lane) -> None:
    for i in range(10):
        lane.post(f"ok-{i}", "bulk")
    row = lane.row("bulk")
    assert (row["admitted"], row["client_aborts"], row["abandoned"]) == (10, 0, 0)


def test_an_unknown_class_is_refused_without_reaching_the_engine(lane: Lane) -> None:
    response = lane.post("typo", "blk-synthetic")
    assert response.status_code == 400
    assert "bulk" in response.json()["error"]["message"]
    assert "blk-synthetic" not in response.text
    assert lane.engine.arrived == []
    assert lane.metrics()["unclassified_rejected"] == 1


def test_a_full_queue_refuses_at_the_door_and_keeps_what_it_holds(lane: Lane) -> None:
    lane.configure(max_waiting_per_class=1)
    running = lane.start("running", "bulk", hold=True)
    until(lambda: lane.engine.arrived == ["running"])
    waiting = lane.start("waiting", "bulk")
    lane.queued("bulk", 1)
    assert lane.post("overflow", "bulk").status_code == 429
    lane.engine.release_all()
    assert (running.result(WAIT_S).status_code, waiting.result(WAIT_S).status_code) == (200, 200)
    assert lane.row("bulk")["rejected"] == 1


@pytest.mark.parametrize("path", [CHAT, "/tokenize"])
def test_an_oversized_body_is_refused(lane: Lane, path: str) -> None:
    lane.configure(max_body_bytes=10)
    assert lane.post("big", path=path, content=b"x" * 11).status_code == 413
    assert lane.engine.arrived == []


def test_cheap_calls_do_not_queue(lane: Lane) -> None:
    held = lane.start("held", "bulk", hold=True)
    until(lambda: lane.engine.arrived == ["held"])
    assert lane.post("tok", path="/tokenize").status_code == 200
    assert httpx.get(f"{lane.url}/v1/models", trust_env=False).content == PLAIN
    lane.engine.release_all()
    held.result(WAIT_S)


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/slots"), ("POST", "/slots/0"), ("POST", "/props"), ("POST", "/lora-adapters")],
)
def test_engine_control_endpoints_are_not_forwarded(lane: Lane, method: str, path: str) -> None:
    assert httpx.request(method, lane.url + path, trust_env=False).status_code == 404
    assert lane.engine.arrived == []


# -- failures -----------------------------------------------------------------


def test_an_unreachable_engine_is_a_502_and_frees_the_slot(lane: Lane) -> None:
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{unused.getsockname()[1]}"
    lane.engine_url = dead
    lane.configure()
    assert [lane.post(f"n{i}", "bulk").status_code for i in range(3)] == [502, 502, 502]
    row = lane.row("bulk")
    assert (row["failures"], row["active"], row["waiting"]) == (3, 0, 0)


def test_an_engine_error_is_forwarded_and_counted(lane: Lane) -> None:
    assert lane.post("boom", "bulk", headers={"x-stub-status": "500"}).status_code == 500
    assert lane.row("bulk")["failures"] == 1


def test_a_cut_off_answer_never_looks_complete(lane: Lane) -> None:
    lane.engine.release("cut-mid")
    with pytest.raises(httpx.RemoteProtocolError):
        lane.post("cut", "bulk", headers={"x-stub-mode": "break"})
    until(lambda: lane.row("bulk")["active"] == 0)
    assert lane.row("bulk")["failures"] == 1


def test_a_failing_ledger_does_not_fail_the_request(lane: Lane) -> None:
    lane.db.mkdir()  # a directory where the database should be
    assert lane.post("still-served", "bulk").content == PLAIN
    assert lane.metrics()["ledger_errors"] == 1


# -- metrics and ledger -------------------------------------------------------


def test_every_admission_writes_one_ledger_row(lane: Lane) -> None:
    lane.post("a", "interactive")
    lane.post("b", "bulk")
    lane.post("direct", path="/tokenize")
    lane.post("refused", "nope")
    rows = ledger.tail(lane.db)
    assert [(r["class"], r["priority"], r["active"], r["slots"]) for r in rows] == [
        ("bulk", 4, 1, 1),
        ("interactive", 1, 1, 1),
    ]


def test_metrics_show_depth_waits_and_failures_per_class(lane: Lane) -> None:
    running = lane.start("running", "bulk", hold=True)
    until(lambda: lane.engine.arrived == ["running"])
    waiting = lane.start("waiting", "scheduled")
    lane.queued("scheduled", 1)
    during = lane.metrics()["classes"]
    assert (during["bulk"]["active"], during["scheduled"]["waiting"]) == (1, 1)
    assert during["scheduled"]["wait_p50_s"] is None
    time.sleep(0.2)
    lane.engine.release_all()
    running.result(WAIT_S)
    waiting.result(WAIT_S)
    after = lane.row("scheduled")
    assert after["wait_p50_s"] >= 0.2
    assert after["wait_p95_s"] >= after["wait_p50_s"]


def test_metrics_need_a_read_token(lane: Lane) -> None:
    url = f"{lane.url}/dispatch/metrics"
    assert httpx.get(url, trust_env=False).status_code == 401
    assert httpx.get(url, headers=auth("wrong"), trust_env=False).status_code == 403
    assert httpx.get(f"{lane.url}/dispatch/health", trust_env=False).status_code == 200


def test_the_proxy_keeps_its_state_in_the_registry(settings: Settings) -> None:
    proxy = create_proxy(settings)
    assert proxy.ledger_db == settings.registry_dir / "dispatch.db"
    assert proxy.tokens_file == settings.tokens_file


# -- the real process ---------------------------------------------------------


def test_stopping_the_process_waits_for_requests_in_flight(lane: Lane) -> None:
    """``python -m gpudrome.proxy`` as deployed: its own logging setup, a
    SIGTERM while one request runs and one waits, and both still answered."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    process = subprocess.Popen(  # noqa: S603 — our own interpreter and module, fixed argv
        [sys.executable, "-m", "gpudrome.proxy", "--host", "127.0.0.1", "--port", str(port)],
        env={
            **os.environ,
            "GPUDROME_DATA_ROOT": str(lane.settings.data_root),
            "GPUDROME_PROXY_REQUIRE_TOKEN": "false",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:

        def listening() -> bool:
            with socket.socket() as probe:
                return probe.connect_ex(("127.0.0.1", port)) == 0

        until(listening)
        path = f"{CHAT}?key=CANARYprocess"
        running = lane.start("running", "bulk", hold=True, base=url, path=path)
        until(lambda: lane.engine.arrived == ["running"])
        waiting = lane.start("waiting", "bulk", base=url, path=path)
        until(lambda: _waiting(url) == 1)
        process.send_signal(signal.SIGTERM)
        time.sleep(1)
        assert process.poll() is None
        assert not running.done()
        lane.engine.release("running")
        assert running.result(WAIT_S).content == PLAIN
        assert waiting.result(WAIT_S).content == PLAIN
        output = process.communicate(timeout=WAIT_S)[0]
    finally:
        process.kill()
        process.wait()
    assert output.count("admitted class=bulk") == 2
    assert "CANARY" not in output
    assert len(ledger.tail(lane.db)) == 2


def _waiting(url: str) -> int:
    response = httpx.get(f"{url}/dispatch/metrics", headers=auth(READ_TOKEN), trust_env=False)
    return int(response.json()["classes"]["bulk"]["waiting"])


# -- privacy ------------------------------------------------------------------


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=1)
        self.lines: list[str] = []
        self.setFormatter(logging.Formatter("%(name)s %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


@contextmanager
def every_log_line() -> Iterator[Capture]:
    """Everything any logger emits at any level, tracebacks included."""
    capture = Capture()
    loggers = [logging.getLogger(n) for n in ("", "uvicorn", "uvicorn.error", "uvicorn.access")]
    levels = [(lg, lg.level) for lg in loggers]
    for lg in loggers:
        lg.addHandler(capture)
    loggers[0].setLevel(1)
    try:
        yield capture
    finally:
        for lg, level in levels:
            lg.removeHandler(capture)
            lg.setLevel(level)


def test_content_never_reaches_logs_ledger_or_metrics(
    lane: Lane, capfd: pytest.CaptureFixture[str]
) -> None:
    """The planted-leak test: one canary in every place a client's or the
    engine's text can be, along every path through the proxy."""
    canary = "CANARY7f3a"
    body = f'{{"messages":[{{"content":"{canary}-prompt"}}]}}'.encode()
    headers = {
        "authorization": f"Bearer {canary}-token",
        "x-custom": f"{canary}-header",
        "x-stub-mode": "echo",  # the answer and a response header carry it back
    }
    path = f"{CHAT}?key={canary}-query"
    mapped = {hashlib.sha256(f"{canary}-token".encode()).hexdigest(): "bulk"}
    lane.configure(tokens=mapped)
    with every_log_line() as logs:
        assert (
            canary.encode()
            in lane.post("ok", "bulk", headers=headers, content=body, path=path).content
        )
        lane.post("err", "bulk", headers={**headers, "x-stub-status": "500"}, content=body)
        lane.engine.release("cut-mid")
        with pytest.raises(httpx.RemoteProtocolError):
            lane.post(
                "cut", "bulk", headers={**headers, "x-stub-mode": "break"}, content=body, path=path
            )
        claim = {**headers, "X-Job-Class": f"{canary}-class"}
        assert lane.post("unknown", headers=claim, content=body, path=path).status_code == 400
        stranger = {**claim, "authorization": f"Bearer {canary}-stranger"}
        assert lane.post("stranger", headers=stranger, content=body, path=path).status_code == 200
        lane.post("direct", headers=headers, content=body, path=f"/tokenize?key={canary}-query")
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            lane.engine_url = f"http://127.0.0.1:{unused.getsockname()[1]}"
        lane.configure(tokens=mapped)
        lane.post("down", "bulk", headers=headers, content=body, path=path)
        lane.config_file.write_text(f'{{"unmapped_class": "{canary}-config"}}')
        metrics = json.dumps(lane.metrics())
        until(lambda: lane.proxy.scheduler.active() == 0)

    printed = capfd.readouterr()
    haystacks = {
        "logs": "\n".join(logs.lines),
        "stdout": printed.out,
        "stderr": printed.err,
        "metrics": metrics,
        "ledger": b"".join(p.read_bytes() for p in lane.db.parent.glob("dispatch.db*")).decode(
            "latin-1"
        ),
    }
    assert any("admitted class=bulk" in line for line in logs.lines)  # the net is live
    assert "bulk" in haystacks["ledger"]
    assert {name for name, text in haystacks.items() if canary in text} == set()


def test_log_capture_helper_sees_debug_lines_from_any_logger() -> None:
    with every_log_line() as logs:
        logging.getLogger("synthetic.module").debug("seen")
    assert logs.lines == ["synthetic.module seen"]
