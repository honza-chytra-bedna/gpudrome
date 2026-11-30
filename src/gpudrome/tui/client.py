# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The HTTP side: connect check, the feeds, the event stream, bump and un-bump.

No method raises for a server or network problem: each answers with a value or a
sentence for the operator. Neither ever contains the token.
"""

import contextlib
import json
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from gpudrome.tui import wire
from gpudrome.tui.config import ConfigError, Server, read_token
from gpudrome.tui.model import Board, Event, Sample

TIMEOUT = httpx.Timeout(10.0, connect=5.0)
# The manager ends an event stream after 25 s; silence past that is a dead link.
STREAM_TIMEOUT = httpx.Timeout(40.0, connect=5.0)
# How often the board asks, and so the step of the locally collected GPU history.
POLL_S = 5.0
# One hour at the server's 5 s step (§4.3), also the local fallback's depth.
HISTORY_LEN = 720

EXIT_CODES = {"connected": 0, "unreachable": 1, "wrong-scope": 3}


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Connection:
    outcome: str  # connected | unreachable | wrong-scope
    detail: str
    token_name: str | None = None
    # None: the server cannot say what this token may do.
    scopes: frozenset[str] | None = None
    rev: str | None = None

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.outcome]

    @property
    def admin(self) -> bool:
        return self.scopes is not None and "admin" in self.scopes


def _reason(resp: httpx.Response) -> str:
    """The server's refusal in its own words: ``code`` and ``message`` from a job
    route, ``hint`` from the pinned-box guard."""
    try:
        body = resp.json()
    except ValueError:
        return f"HTTP {resp.status_code}"
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        parts = (wire._text(detail.get(key)) for key in ("code", "message", "hint"))
        detail = ": ".join(part for part in parts if part)
    text = wire._text(detail)
    return f"HTTP {resp.status_code}" + (f": {text}" if text else "")


def _network(exc: httpx.HTTPError, url: str) -> str:
    text = str(exc)
    if "SSL" in text or "CERTIFICATE" in text.upper():
        return (
            f"TLS failed for {url}. Use the host name the certificate was issued for;"
            " a short name or an IP address may not match it"
        )
    if isinstance(exc, httpx.TimeoutException):
        return f"no answer from {url} in time"
    return f"cannot reach {url}"


class Api:
    def __init__(
        self,
        server: Server,
        token: str,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.server = server
        self.clock = clock
        headers = {"Authorization": f"Bearer {token}"}
        # No redirects: the token goes to the configured server and nowhere else.
        self._http = httpx.AsyncClient(
            base_url=server.url, headers=headers, timeout=TIMEOUT, transport=transport
        )
        self._local: deque[Sample] = deque(maxlen=HISTORY_LEN)
        self._history_supported = True

    @classmethod
    def open(
        cls,
        server: Server,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> "Api":
        """Reads the token file now; raises ``ConfigError``."""
        return cls(server, read_token(server.token_file), transport, clock)

    async def close(self) -> None:
        await self._http.aclose()

    def _open_only(self) -> None:
        """The board's timer can tick once more while the screen is being left."""
        if self._http.is_closed:
            raise ApiError("the connection is closed")

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        self._open_only()
        try:
            return await self._http.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(_network(exc, self.server.url)) from None
        except (httpx.InvalidURL, ValueError):
            raise ApiError("the URL cannot be used") from None

    async def _get(self, url: str, params: dict[str, float] | None = None) -> Any:
        resp = await self._send("GET", url, params=params)
        if resp.status_code != httpx.codes.OK:
            raise ApiError(_reason(resp), resp.status_code)
        try:
            return resp.json()
        except ValueError:
            raise ApiError("the answer is not JSON") from None

    async def check(self) -> Connection:
        """Is it there, is it a dispatcher, and what may this token do?"""
        try:
            rev = None
            with contextlib.suppress(ApiError):
                health = await self._get(wire.HEALTH)
                rev = wire._text(wire._dict(health).get("rev"))
            name: str | None = None
            scopes: frozenset[str] | None = None
            try:
                who = await self._get(wire.WHOAMI)
                name, scopes = wire.token_name(who), wire.scopes(who)
            except ApiError as exc:
                if exc.status != httpx.codes.NOT_FOUND:
                    raise
            wire.queue(await self._get(wire.QUEUE))
        except ApiError as exc:
            if exc.status in (httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN):
                return Connection("wrong-scope", f"the server refused the token ({exc})")
            if exc.status == httpx.codes.NOT_FOUND:
                return Connection("unreachable", "that server has no GPU job queue (HTTP 404)")
            return Connection("unreachable", str(exc))
        except ValueError:
            return Connection("unreachable", "that server's answer is not a job queue")
        return Connection("connected", "connected", name, scopes, rev)

    async def _feed(
        self, board: Board, name: str, url: str, parse: Callable[[Any], Any]
    ) -> Any | None:
        """One feed's answer, or None with the board told why. The caller keeps
        the last good value, so an old one stays visible and marked."""
        try:
            value = parse(await self._get(url))
        except ApiError as exc:
            board.errors[name] = str(exc)
            return None
        except ValueError:
            board.errors[name] = "the answer has an unexpected shape"
            return None
        board.errors.pop(name, None)
        return value

    async def refresh_queue(self, board: Board) -> None:
        queue = await self._feed(board, "queue", wire.QUEUE, wire.queue)
        if queue is not None:
            board.queue, board.queue_at = queue, self.clock()

    async def refresh_traffic(self, board: Board) -> None:
        base = self.server.metrics_base
        if base is None:
            board.errors["traffic"] = "no metrics_url for this server"
            return
        traffic = await self._feed(board, "traffic", base + wire.METRICS, wire.traffic)
        if traffic is not None:
            board.traffic = traffic

    async def _server_history(self, board: Board) -> bool:
        """Fetch what is new in the server's ring buffer (§4.3) and merge it."""
        held = board.history if board.server_history else ()
        since = {"since": held[-1].ts} if held else None
        try:
            resp = await self._get(wire.GPU_HISTORY, since)
            step, new = wire.history(resp)
        except ApiError as exc:
            # A server without that endpoint: stop asking, graph what we see.
            self._history_supported = exc.status != httpx.codes.NOT_FOUND
            return board.server_history and self._history_supported
        except ValueError:
            return board.server_history
        merged = {s.ts: s for s in (*held, *new)}
        board.history = tuple(merged[ts] for ts in sorted(merged))[-HISTORY_LEN:]
        board.history_step_s = step
        return True

    async def refresh_gpu(self, board: Board) -> None:
        telemetry = await self._feed(board, "telemetry", wire.TELEMETRY, wire.telemetry)
        if telemetry is not None:
            board.telemetry = telemetry
            if telemetry.gpus:
                self._local.append(Sample(self.clock(), telemetry.gpus))
        if self._history_supported and await self._server_history(board):
            board.server_history = True
        else:
            board.history, board.server_history = tuple(self._local), False
            board.history_step_s = POLL_S

    async def refresh(self, board: Board) -> None:
        """Every feed once, in turn."""
        await self.refresh_queue(board)
        await self.refresh_gpu(board)
        await self.refresh_traffic(board)

    async def events(
        self, after: int, follow: bool, on_open: Callable[[], None] | None = None
    ) -> AsyncIterator[Event]:
        """The ledger's events past *after*. Each one says the queue has changed."""
        params = {"after": after, "follow": "true" if follow else "false"}
        self._open_only()
        try:
            async with self._http.stream(
                "GET", wire.EVENTS, params=params, timeout=STREAM_TIMEOUT
            ) as resp:
                if resp.status_code != httpx.codes.OK:
                    await resp.aread()
                    raise ApiError(_reason(resp), resp.status_code)
                if on_open is not None:
                    on_open()
                async for line in resp.aiter_lines():
                    # Only a complete row counts: `data:` follows its `id:`.
                    if line.startswith("data:"):
                        try:
                            found = wire.event(json.loads(line[5:]))
                        except ValueError:
                            continue
                        if found is not None:
                            yield found
        except httpx.HTTPError as exc:
            raise ApiError(_network(exc, self.server.url)) from None

    async def bump(self, job_id: str, reason: str) -> None:
        await self._change("POST", wire.bump_path(job_id), wire.bump_body(reason))

    async def unbump(self, job_id: str) -> None:
        await self._change("DELETE", wire.bump_path(job_id), None)

    async def _change(self, method: str, path: str, body: dict[str, str] | None) -> None:
        resp = await self._send(method, path, json=body)
        if resp.status_code == httpx.codes.NOT_FOUND:
            raise ApiError(f"{_reason(resp)} (no such job, or a server without bump)", 404)
        if not resp.is_success:
            raise ApiError(_reason(resp), resp.status_code)


__all__ = ["EXIT_CODES", "Api", "ApiError", "ConfigError", "Connection"]
