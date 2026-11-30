# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Request-lane configuration: classes, priorities, token mapping, slot policy.

A box-local JSON file in the registry (it names token hashes, and the admin API
that will edit it later writes there, like ``pinned.json``). A missing file means
the five built-in classes (decided 2026-11-28).
The file is re-read when it changes, so an edit needs no restart — restarting the
proxy would cut in-flight requests.
"""

import hashlib
import logging
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

log = logging.getLogger(__name__)

# Lower number = more urgent.
DEFAULT_CLASSES: dict[str, int] = {
    "transcription": 0,
    "interactive": 1,
    "scheduled": 2,
    "adhoc": 3,
    "bulk": 4,
}


class DispatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    upstream_url: str = "http://127.0.0.1:8081"
    # None = ask the running engine (/props ``total_slots``). A number above what
    # the engine really has would move the queue back inside llama.cpp, where it
    # is FIFO and priority is lost, so the engine's answer always caps it.
    slots: int | None = Field(default=None, ge=1)
    # Slots only interactive classes may fill, so a batch never takes them all.
    # Clamped to slots-1: on today's --parallel 1 nothing is reserved, otherwise
    # no batch request could ever run.
    reserved_interactive_slots: int = Field(default=1, ge=0)
    # Classes with priority <= this are interactive (P0 transcription, P1).
    interactive_max_priority: int = Field(default=1, ge=0)
    # Aging: a waiting non-interactive request gains one priority level per step,
    # never reaching the interactive tier.
    aging_step_s: float = Field(default=120.0, gt=0)
    # Anti-starvation against a continuous interactive stream: when no
    # non-interactive request has been admitted for this long while one waits, it
    # takes the next slot it is allowed to take. Keep it under the longest wait
    # any client tolerates.
    starve_after_s: float = Field(default=600.0, gt=0)
    classes: dict[str, int] = Field(default_factory=lambda: dict(DEFAULT_CLASSES))
    # What every caller without a mapped token runs as. Must be the least urgent
    # class: an unmapped caller is capped at P4 (bulk).
    unmapped_class: str = "bulk"
    # sha256(bearer token) -> class. Never plaintext (the auth.py rule).
    tokens: dict[str, str] = Field(default_factory=dict)
    # Bounds on what WAITING requests may hold in memory. Both refuse at the door;
    # nothing already queued or admitted is ever dropped.
    max_waiting_per_class: int = Field(default=500, ge=1)
    max_body_bytes: int = Field(default=64 * 1024**2, ge=1)

    @model_validator(mode="after")
    def _references_exist(self) -> Self:
        if not self.classes:
            raise ValueError("classes must not be empty")
        if any(p < 0 for p in self.classes.values()):
            raise ValueError("priorities must be >= 0")
        if self.unmapped_class not in self.classes:
            raise ValueError("unmapped_class is not a configured class")
        lowest = self.classes[self.unmapped_class]
        if lowest < max(self.classes.values()) or lowest <= self.interactive_max_priority:
            raise ValueError("unmapped_class must be the least urgent, non-interactive class")
        if set(self.tokens.values()) - set(self.classes):
            raise ValueError("a token maps to a class that is not configured")
        return self

    def classify(self, header: str | None, token: str | None) -> str:
        """The class a request runs as.

        **Only a mapped token buys a class.** Without one the caller runs as
        ``unmapped_class`` and its header is ignored, whatever it says.
        With one, the token implies the class and is a **ceiling**:
        the header may ask for the same or a less urgent class, and a more urgent
        claim is lowered to the token's own.

        Raises ``UnknownClassError`` when a mapped caller names a class that is not
        configured: a typo that silently ran as something else would be invisible
        until something starved.
        """
        mapped = None
        if token is not None:
            mapped = self.tokens.get(hashlib.sha256(token.encode()).hexdigest())
        if mapped is None:
            return self.unmapped_class
        if header is None:
            return mapped
        if header not in self.classes:
            raise UnknownClassError
        return mapped if self.classes[header] < self.classes[mapped] else header


class UnknownClassError(ValueError):
    """The request named a class that is not configured."""


class ConfigFile:
    """``current()`` returns the config on disk, re-read when the file changes.

    An invalid file at start raises (fail loud, before serving anything). An
    invalid edit later keeps the last good config: a typo must not take down a
    proxy that has requests in flight.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stamp = self._stat()
        self._config = self._load()

    def _stat(self) -> tuple[int, int] | None:
        try:
            st = self._path.stat()
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _load(self) -> DispatchConfig:
        if self._stamp is None:
            return DispatchConfig()
        return DispatchConfig.model_validate_json(self._path.read_text())

    def current(self) -> DispatchConfig:
        stamp = self._stat()
        if stamp != self._stamp:
            self._stamp = stamp
            try:
                self._config = self._load()
            except (OSError, ValidationError, UnicodeDecodeError) as exc:
                # Type only: a validation message quotes the file's values.
                log.error(
                    "dispatch config rejected, keeping the last good one: %s", type(exc).__name__
                )
        return self._config
