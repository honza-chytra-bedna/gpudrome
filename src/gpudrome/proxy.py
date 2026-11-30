# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The request lane: a priority-aware proxy in front of the resident llama.cpp.

Run it as **its own process** (``python -m gpudrome.proxy``, one worker: the
queue is in memory). It is in the data path, so it must not share the manager's
lifecycle — a manager deploy would cut every in-flight request (§4.6). The
engine's own port stays reachable for anyone who bypasses it.

The rules (§4.8):

* Only **waiting** requests are ordered. An admitted request is never paused,
  killed or timed out here; the upstream client has no read timeout on purpose.
  The one thing that ends it early is its own client hanging up, which is passed
  on so the slot frees, as it would on a direct connection.
* Responses are relayed as raw bytes as they arrive, streaming included.
* Bodies, headers, query strings and exception messages are never logged or
  stored: only the class and counters.
* With ``proxy_require_token`` (the default) everything forwarded to the engine
  takes a token, health checks excepted, and that token stops here.
* The job lane (§4.9) shares the slots through a **hold** (``dispatch.hold``):
  while one is live, requests wait unless it lets them in. A request names its
  lease in ``X-Job-Lease``, which is never forwarded.
"""

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, MutableMapping
from http import HTTPStatus
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from gpudrome.auth import Scope, hash_token, load_tokens
from gpudrome.dispatch import hold as holds
from gpudrome.dispatch import ledger
from gpudrome.dispatch.config import ConfigFile, UnknownClassError
from gpudrome.dispatch.metrics import Metrics
from gpudrome.dispatch.scheduler import Scheduler, Ticket
from gpudrome.settings import Settings

log = logging.getLogger(__name__)

Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

DEFAULT_PORT = 8101
CLASS_HEADER = b"x-job-class"
LEASE_HEADER = b"x-job-lease"

# POSTs that occupy a generation slot, so they queue.
QUEUED = frozenset(
    {
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/completions",
        "/completions",
        "/completion",
        "/infill",
        "/v1/responses",
        "/responses",
        "/v1/messages",
        "/v1/embeddings",
        "/embeddings",
        "/embedding",
        "/v1/rerank",
        "/rerank",
        "/reranking",
    }
)
# Cheap calls forwarded at once. Everything on neither list is refused: llama.cpp
# also has control endpoints (/slots erase, /props, /lora-adapters) and /slots can
# show other clients' prompts.
DIRECT = {
    "GET": frozenset({"/health", "/v1/health", "/models", "/v1/models", "/props", "/metrics"}),
    "POST": frozenset({"/tokenize", "/detokenize", "/apply-template", "/v1/messages/count_tokens"}),
}

# RFC 9110 §7.6.1: these describe one connection, not the message.
HOP_BY_HOP = frozenset(
    {
        b"connection",
        b"keep-alive",
        b"proxy-authenticate",
        b"proxy-authorization",
        b"proxy-connection",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
    }
)

# Liveness only: monitors probe these without credentials.
OPEN_PROBES = frozenset({"/health", "/v1/health"})

SLOT_REFRESH_S = 15.0
CONNECT_TIMEOUT_S = 10.0
PROBE_TIMEOUT_S = 2.0
# How often a hold is looked at again: it can appear, lapse or lift with no
# request arriving or finishing.
HOLD_TICK_S = 0.5


class _ClientGoneError(Exception):
    pass


def _end_to_end(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    named = {
        token.strip().lower()
        for key, value in headers
        if key.lower() == b"connection"
        for token in value.split(b",")
    }
    return [(k, v) for k, v in headers if k.lower() not in HOP_BY_HOP | named]


def _bearer(headers: dict[bytes, bytes]) -> str | None:
    scheme, _, token = headers.get(b"authorization", b"").decode("latin-1").partition(" ")
    return token.strip() or None if scheme.lower() == "bearer" else None


async def _reply(send: Send, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _error(send: Send, status: int, message: str) -> None:
    # The OpenAI error shape, so client libraries surface the message.
    await _reply(send, status, {"error": {"message": message, "type": "dispatch_error"}})


async def _read_body(receive: Receive, limit: int) -> bytes | None:
    """The whole request body, or None if it exceeds *limit*."""
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise _ClientGoneError
        body += message.get("body", b"")
        if len(body) > limit:
            return None
        if not message.get("more_body", False):
            return bytes(body)


async def _until_disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def _unless_gone(work: "asyncio.Future[Any]", gone: "asyncio.Future[None]") -> None:
    """Await *work*, cancelling it if the client hangs up first."""
    await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
    if work.done():
        work.result()
        return
    work.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await work
    raise _ClientGoneError


class RequestProxy:
    """The ASGI application. Raw ASGI so no layer buffers or rewrites bytes."""

    def __init__(  # noqa: PLR0913 — every file and clock is injected for tests
        self,
        *,
        config_file: Path,
        ledger_db: Path,
        tokens_file: Path,
        hold_file: Path,
        ack_file: Path,
        require_token: bool = True,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = ConfigFile(config_file)
        self.ledger_db = ledger_db
        self.tokens_file = tokens_file
        self.require_token = require_token
        self.holds = holds.HoldFile(hold_file)
        self.ack_file = ack_file
        self._wall = wall_clock
        # What the job lane last heard, so an idle proxy stops writing.
        self._ack_busy = False
        self._ticker: asyncio.Task[None] | None = None
        self.scheduler = Scheduler(self.config.current, clock, self._may_admit, self._hold_limit)
        self.metrics = Metrics()
        self._clock = clock
        self._slots_checked = float("-inf")
        self._engine_slots: int | None = None
        self._client: httpx.AsyncClient | None = None
        # httpx logs request URLs and httpcore logs headers; both carry secrets.
        for name in ("httpx", "httpcore"):
            logging.getLogger(name).setLevel(logging.WARNING)

    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                # NO read/write/pool timeout: an admitted request runs as long as
                # it runs. Only failing to reach the engine at all is bounded.
                timeout=httpx.Timeout(None, connect=CONNECT_TIMEOUT_S),
                # The scheduler is the only limit; and no connection reuse, so a
                # socket the engine closed while idle cannot fail a request.
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=0),
                trust_env=False,
                # One client's cookie must never ride on another client's request.
                cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
            )
            # Forward what the client sent; adding Accept-Encoding would hand it
            # bytes it never said it could decode.
            self._client.headers.clear()
        return self._client

    async def aclose(self) -> None:
        if self._ticker is not None:
            self._ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ticker
            self._ticker = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __call__(self, scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] != "http":
            return
        method, path = scope["method"], scope["path"]
        try:
            if path.startswith("/dispatch/"):
                await self._own(scope, send)
            elif self.require_token and not await self._authorised(scope, send):
                return
            elif method == "POST" and path in QUEUED:
                await self._queued(scope, receive, send)
            elif path in DIRECT.get(method, ()):
                await self._direct(scope, receive, send)
            else:
                await _error(send, 404, "not forwarded by the dispatcher")
        except _ClientGoneError:
            return

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                self._ticker = asyncio.ensure_future(self._tick())
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await self.aclose()
                await send({"type": "lifespan.shutdown.complete"})
                return

    # -- the job lane's hold --------------------------------------------------

    def _may_admit(self, ticket: Ticket) -> bool:
        hold = self.holds.current(self._wall())
        if hold is None or hold.holder_sha256 is None:
            return True
        if ticket.lease != hold.holder_sha256:
            return False
        # Exclusive: not beside a request admitted before the hold, even with room
        # under the holder's own cap.
        return all(t.lease == hold.holder_sha256 for t in self.scheduler.admitted())

    def _hold_limit(self) -> int | None:
        hold = self.holds.current(self._wall())
        return None if hold is None else hold.limit

    def _sync_hold(self) -> None:
        """Apply the hold as it stands, then say what that leaves in the engine."""
        now = self._wall()
        # Read before admitting: an ack must never name a hold newer than the
        # one the admissions were judged by.
        hold = self.holds.current(now)
        self.scheduler.refresh()
        holder = None if hold is None else hold.holder_sha256

        def others(tickets: list[Ticket]) -> list[Ticket]:
            return [t for t in tickets if holder is None or t.lease != holder]

        waiting = others(self.scheduler.waiting())
        busy = hold is not None or bool(waiting)
        if not (busy or self._ack_busy):
            return
        ack = holds.Ack(
            ts=now,
            hold_id=None if hold is None else hold.id,
            others_active=len(others(self.scheduler.admitted())),
            waiting_min_priority=min((t.priority for t in waiting), default=None),
        )
        try:
            holds.write_ack(self.ack_file, ack)
        except OSError as exc:
            log.error("dispatch ack write failed: %s", type(exc).__name__)
            return
        self._ack_busy = busy

    async def _tick(self) -> None:
        while True:
            try:
                self._sync_hold()
            # Deliberately broad: if this loop dies, a lapsed hold is never noticed.
            except Exception as exc:
                log.error("dispatch hold check failed: %s", type(exc).__name__)
            await asyncio.sleep(HOLD_TICK_S)

    # -- the dispatcher's own endpoints --------------------------------------

    async def _own(self, scope: Message, send: Send) -> None:
        method, path = scope["method"], scope["path"]
        if method == "GET" and path == "/dispatch/health":
            await _reply(send, 200, {"status": "ok", "service": "gpudrome-dispatch"})
            return
        if method != "GET" or path != "/dispatch/metrics":
            await _error(send, 404, "no such dispatcher endpoint")
            return
        token = _bearer(dict(scope["headers"]))
        if token is None:
            await _error(send, 401, "bearer token required")
            return
        actor = load_tokens(self.tokens_file).get(hash_token(token))
        if actor is None or not actor.grants(Scope.READ):
            await _error(send, 403, "scope 'read' required")
            return
        await self._refresh_slots()
        snapshot = self.metrics.snapshot(self.scheduler, self.config.current().classes)
        hold = self.holds.current(self._wall())
        snapshot["hold"] = None if hold is None else hold.id
        await _reply(send, 200, snapshot)

    async def _authorised(self, scope: Message, send: Send) -> bool:
        """Answer 401/403 and return False unless the caller may use the engine."""
        if scope["method"] == "GET" and scope["path"] in OPEN_PROBES:
            return True
        token = _bearer(dict(scope["headers"]))
        if token is None:
            await _error(send, 401, "bearer token required")
            return False
        digest = hash_token(token)
        if digest in self.config.current().tokens:
            return True
        actor = load_tokens(self.tokens_file).get(digest)
        # ``jobs``, not ``read``: a monitoring token must not buy GPU time.
        if actor is None or not actor.grants(Scope.JOBS):
            await _error(send, 403, "token not allowed to use the engine")
            return False
        return True

    # -- forwarding ----------------------------------------------------------

    async def _refresh_slots(self) -> None:
        """Size the scheduler to the engine. Lazy and throttled; an unreachable
        engine keeps its last known answer."""
        config = self.config.current()
        now = self._clock()
        if now - self._slots_checked >= SLOT_REFRESH_S:
            self._slots_checked = now
            found = await self._probe_slots(config.upstream_url)
            if found is not None:
                self._engine_slots = found
            elif self._engine_slots is None:
                # Never heard from it: ask again next time, not in 15 s.
                self._slots_checked = float("-inf")
        known = [n for n in (config.slots, self._engine_slots) if n is not None]
        if known:
            self.scheduler.set_capacity(min(known))

    async def _probe_slots(self, upstream_url: str) -> int | None:
        try:
            response = await self.client().get(
                f"{upstream_url.rstrip('/')}/props", timeout=PROBE_TIMEOUT_S
            )
            response.raise_for_status()
            value = response.json()["total_slots"]
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError) as exc:
            log.warning("slot probe failed: %s", type(exc).__name__)
            return None
        return value if isinstance(value, int) and value > 0 else None

    async def _queued(self, scope: Message, receive: Receive, send: Send) -> None:
        config = self.config.current()
        headers = dict(scope["headers"])
        named = headers.get(CLASS_HEADER)
        try:
            cls = config.classify(
                None if named is None else named.decode("latin-1").strip(), _bearer(headers)
            )
        except UnknownClassError:
            self.metrics.unclassified_rejected += 1
            # The value is not echoed or logged: it is client-supplied text.
            await _error(
                send, 400, f"unknown X-Job-Class; configured: {', '.join(sorted(config.classes))}"
            )
            return
        # The body is read before queueing, so the only thing left to hear from
        # the client is a hang-up.
        body = await _read_body(receive, config.max_body_bytes)
        if body is None:
            self.metrics.count(cls, "rejected")
            await _error(send, 413, "request body too large")
            return
        await self._refresh_slots()
        secret = headers.get(LEASE_HEADER)
        lease = None if secret is None else hashlib.sha256(secret.strip()).hexdigest()
        hold = self.holds.current(self._wall())
        # Requests a hold keeps waiting must not fill the queue against its holder.
        holder = hold is not None and lease is not None and lease == hold.holder_sha256
        if not holder and self.scheduler.depth(cls) >= config.max_waiting_per_class:
            self.metrics.count(cls, "rejected")
            await _error(send, 429, "queue for this class is full")
            return

        gone = asyncio.ensure_future(_until_disconnect(receive))
        admitted = asyncio.Event()
        # The priority comes from the config this request was classified under.
        ticket = self.scheduler.submit(cls, config.classes[cls], admitted.set, lease)
        self._sync_hold()
        try:
            try:
                await _unless_gone(asyncio.ensure_future(admitted.wait()), gone)
            except _ClientGoneError:
                self.metrics.count(cls, "abandoned")
                raise
            await self._admit(ticket)
            await self._relay_watched(scope, body, send, gone, cls)
        finally:
            self.scheduler.finish(ticket)
            self._sync_hold()
            gone.cancel()

    async def _admit(self, ticket: Ticket) -> None:
        self.metrics.admitted(ticket.cls, ticket.wait_s)
        log.info("admitted class=%s wait_ms=%d", ticket.cls, ticket.wait_s * 1000)
        try:
            admission = ledger.Admission(
                cls=ticket.cls,
                priority=ticket.priority,
                wait_ms=int(ticket.wait_s * 1000),
                active=self.scheduler.active(),
                slots=self.scheduler.capacity,
            )
            await asyncio.to_thread(ledger.record_admission, self.ledger_db, admission)
        # Deliberately broad: a full disk must not fail an admitted request.
        except Exception as exc:
            self.metrics.ledger_errors += 1
            log.error("dispatch ledger write failed: %s", type(exc).__name__)

    async def _direct(self, scope: Message, receive: Receive, send: Send) -> None:
        config = self.config.current()
        body = await _read_body(receive, config.max_body_bytes)
        if body is None:
            await _error(send, 413, "request body too large")
            return
        gone = asyncio.ensure_future(_until_disconnect(receive))
        try:
            await self._relay_watched(scope, body, send, gone, None)
        finally:
            gone.cancel()

    async def _relay_watched(
        self,
        scope: Message,
        body: bytes,
        send: Send,
        gone: "asyncio.Future[None]",
        cls: str | None,
    ) -> None:
        sent_all = False

        async def tracked(message: Message) -> None:
            nonlocal sent_all
            # Set before sending: once the last byte is out, the server reports a
            # "disconnect" that is just the exchange completing.
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                sent_all = True
            await send(message)

        work = asyncio.ensure_future(self._relay(scope, body, tracked, cls))
        try:
            await _unless_gone(work, gone)
        except _ClientGoneError:
            if not sent_all and cls is not None:
                self.metrics.count(cls, "client_aborts")
            raise
        finally:
            if not work.done():
                work.cancel()

    async def _relay(self, scope: Message, body: bytes, send: Send, cls: str | None) -> None:
        config = self.config.current()
        url = config.upstream_url.rstrip("/") + scope["path"]
        if scope["query_string"]:
            url += "?" + scope["query_string"].decode("latin-1")
        # Expect: the body is already here, there is nothing left to negotiate.
        drop = {b"host", b"content-length", b"expect", CLASS_HEADER, LEASE_HEADER}
        if self.require_token:
            # The credential was for this proxy; the engine has no use for it.
            drop.add(b"authorization")
        headers = [(k, v) for k, v in _end_to_end(scope["headers"]) if k.lower() not in drop]
        started = False
        try:
            request = self.client().build_request(
                scope["method"],
                url,
                headers=headers,
                content=body if body or scope["method"] == "POST" else None,
            )
            response = await self.client().send(request, stream=True)
            try:
                if response.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR and cls is not None:
                    self.metrics.count(cls, "failures")
                await send(
                    {
                        "type": "http.response.start",
                        "status": response.status_code,
                        "headers": [(k.lower(), v) for k, v in _end_to_end(response.headers.raw)],
                    }
                )
                started = True
                async for chunk in response.aiter_raw():
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                await send({"type": "http.response.body", "body": b""})
            finally:
                await response.aclose()
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            if cls is not None:
                self.metrics.count(cls, "failures")
            # Type only: the message can quote the URL or a header.
            log.warning("upstream failed class=%s error=%s", cls, type(exc).__name__)
            if not started:
                await _error(send, 502, "upstream engine unavailable")
            # Otherwise return without the final chunk: the server then drops the
            # connection, so a cut-off answer can never look complete.


def create_proxy(settings: Settings | None = None, **kwargs: Any) -> RequestProxy:
    st = settings or Settings()
    return RequestProxy(
        config_file=st.dispatch_config_file,
        ledger_db=st.dispatch_db,
        tokens_file=st.tokens_file,
        hold_file=st.dispatch_hold_file,
        ack_file=st.dispatch_ack_file,
        require_token=st.proxy_require_token,
        **kwargs,
    )


def server_config(app: RequestProxy, host: str, port: int) -> uvicorn.Config:
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        access_log=False,
        # The engine's own Server and Date headers are relayed; do not add a second pair.
        server_header=False,
        date_header=False,
        # Shutdown waits for in-flight requests, however long.
        timeout_graceful_shutdown=None,
        lifespan="on",
    )
    # The access log prints query strings. ``access_log=False`` only strips
    # uvicorn's own handler: any handler someone else attaches switches the lines
    # back on, so the logger itself is turned off.
    logging.getLogger("uvicorn.access").disabled = True
    return config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="gpudrome request-lane proxy")
    settings = Settings()
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.Server(server_config(create_proxy(settings), args.host, args.port)).run()


if __name__ == "__main__":
    main()
