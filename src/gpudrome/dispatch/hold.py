# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The two small files through which the job lane (§4.9, in the manager) and the
request lane (§4.8, the proxy) share the engine's slots.

``dispatch-hold.json`` — written by the job lane: how many requests may be
admitted at once, and, while an exclusive job holds the GPU, only that job's. ``dispatch-ack.json``
— written by the proxy: which hold it has applied, how many other requests are
still in the engine, and the most urgent one waiting.

**Never block serving (§4.6):** a hold that keeps requests out must carry an
expiry, so a dead manager's file lapses by itself; and a hold file that cannot be
read or understood is no hold.
"""

import json
import logging
import os
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

log = logging.getLogger(__name__)

# An ack older than this says nothing about the proxy's state now.
ACK_MAX_AGE_S = 5.0


class Hold(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(max_length=64)
    # One admitted request at a time.
    serial: bool = False
    # More than one: an exclusive job's lease width. Absent otherwise, so a proxy
    # predating the field still reads every one-at-a-time hold. It reads a wider
    # one as no hold, and then the job never leaves ``draining``.
    slots: int | None = Field(default=None, ge=2)
    # sha256 of the lease secret whose requests are the only ones admitted.
    holder_sha256: str | None = None
    # Epoch seconds. None = until the file goes (serial mode only).
    expires_at: float | None = None

    @model_validator(mode="after")
    def _exclusion_expires(self) -> Self:
        if self.holder_sha256 is not None and self.expires_at is None:
            raise ValueError("a hold that keeps requests out must expire")
        return self

    @property
    def limit(self) -> int | None:
        """How many requests may be admitted at once; None = no cap of its own."""
        return 1 if self.serial else self.slots


class Ack(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ts: float
    hold_id: str | None = None
    # Admitted requests that are not the holder's.
    others_active: int = Field(ge=0)
    # Priority of the most urgent waiting request that is not the holder's.
    waiting_min_priority: int | None = None


def _write(path: Path, model: BaseModel, exclude: set[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(model.model_dump_json(exclude=exclude))
    os.replace(tmp, path)  # noqa: PTH105 — atomic: a reader never sees half a file


def write_hold(path: Path, hold: Hold | None) -> None:
    if hold is None:
        path.unlink(missing_ok=True)
    else:
        _write(path, hold, exclude={"slots"} if hold.slots is None else None)


def write_ack(path: Path, ack: Ack) -> None:
    _write(path, ack)


class HoldFile:
    """``current(now)`` is the hold in force, re-read when the file changes."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stamp: tuple[int, int, int] | None = None
        self._hold: Hold | None = None

    def current(self, now: float) -> Hold | None:
        try:
            st = self._path.stat()
            stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
            if stamp != self._stamp:
                self._stamp = stamp
                self._hold = None
                self._hold = Hold.model_validate_json(self._path.read_bytes())
        except FileNotFoundError:
            self._stamp, self._hold = None, None
        except (OSError, ValidationError, ValueError) as exc:
            log.error("dispatch hold ignored: %s", type(exc).__name__)
            self._hold = None
        hold = self._hold
        if hold is None or (hold.expires_at is not None and now >= hold.expires_at):
            return None
        return hold


def read_ack(path: Path, now: float) -> Ack | None:
    """The proxy's latest word, or None if there is none recent enough."""
    try:
        ack = Ack.model_validate(json.loads(path.read_bytes()))
    except (OSError, ValidationError, ValueError):
        return None
    return ack if abs(now - ack.ts) <= ACK_MAX_AGE_S else None
