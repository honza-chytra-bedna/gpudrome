# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Typed job specs (§4.2: typed specs only, no shell strings).

A **job type** is the operator's reviewed template (box-local ``registry/jobtypes.json``):
which gpudrome-config profile it runs on, its class, whether it may share the GPU,
how long it gets to yield. A **submission** names a type and may only tighten it.
Every model forbids unknown fields, so there is nowhere to put a command, a path
or a piece of content.
"""

import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

log = logging.getLogger(__name__)

NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
# A pointer such as "repo#12". Refused outright on counters-only jobs.
REF_PATTERN = r"^[A-Za-z0-9._/#-]{1,80}$"
CLOCK_PATTERN = r"^([01]\d|2[0-3]):[0-5]\d$"
# One line, no control characters: a board prints it into a terminal.
DESCRIPTION_PATTERN = r"^[^\x00-\x1f\x7f-\x9f\u2028\u2029]*$"
# How long a bump lasts at most, unless the box says otherwise.
BUMP_CAP_S = 12 * 3600

Name = Annotated[str, Field(pattern=NAME_PATTERN)]
Description = Annotated[str, Field(min_length=1, max_length=120, pattern=DESCRIPTION_PATTERN)]


class Sharing(StrEnum):
    SHAREABLE = "shareable"
    EXCLUSIVE = "exclusive"


class Privacy(StrEnum):
    STANDARD = "standard"
    COUNTERS_ONLY = "counters-only"


class Mode(StrEnum):
    PARALLEL = "parallel"
    SERIAL = "serial"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RequestProfile(Strict):
    """The shape of one item's requests. Pinned with the job; the numbers feed
    the front end, and ``in_flight`` is how many slots a worker can use."""

    in_flight: int = Field(default=1, ge=1, le=64)
    tokens_in: int | None = Field(default=None, ge=0)
    tokens_out: int | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, ge=1)
    thinking: bool = False
    vision: bool = False


class Window(Strict):
    """When a job may run. ``days`` (0 = Monday) name the day the window
    *opens*; an ``end`` at or before ``start`` runs past midnight."""

    days: list[Annotated[int, Field(ge=0, le=6)]] = Field(min_length=1, max_length=7)
    start: str = Field(pattern=CLOCK_PATTERN)
    end: str = Field(pattern=CLOCK_PATTERN)
    tz: str = Field(default="Europe/Prague", max_length=64)

    @model_validator(mode="after")
    def _zone_exists(self) -> Self:
        try:
            ZoneInfo(self.tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("unknown time zone") from exc
        return self


class JobType(Strict):
    profile: Name
    job_class: str = Field(alias="class")
    sharing: Sharing = Sharing.SHAREABLE
    sealed: bool = False
    privacy: Privacy = Privacy.STANDARD
    # How long a worker has, once asked to yield, before its lease is revoked.
    # It must exceed the longest single item (one benchmark match can take 6-9 minutes).
    grace_s: float = Field(default=60.0, gt=0, le=86400)
    # A lease with no call for this long is a dead worker's: its claims free up.
    heartbeat_ttl_s: float = Field(default=60.0, gt=0, le=3600)
    request: RequestProfile = RequestProfile()
    windows: list[Window] = Field(default_factory=list, max_length=14)


class JobTypes(Strict):
    types: dict[Name, JobType] = Field(default_factory=dict)
    # The safety cap on a bump; a single bump may only ask for less.
    bump_cap_s: float = Field(default=BUMP_CAP_S, gt=0, le=7 * 86400)


class Submission(Strict):
    """What a project may say about its job. Everything optional either comes
    from the type or can only make the job more careful than the type is."""

    type: Name
    items_total: int | None = Field(default=None, ge=1, le=100_000_000)
    job_class: str | None = Field(default=None, alias="class", max_length=64)
    sharing: Sharing | None = None
    sealed: bool | None = None
    privacy: Privacy | None = None
    windows: list[Window] | None = Field(default=None, min_length=1, max_length=14)
    ref: str | None = Field(default=None, pattern=REF_PATTERN)
    # The one piece of free text, kept outside the ledger so it can be erased.
    description: Description | None = None


class JobTypesFile:
    """``current()`` returns the job types on disk, re-read when the file changes.
    A missing file means no types (nothing can be submitted); an invalid edit
    keeps the last good set. Unlike the request lane's config it never raises at
    start: the manager must come up even if this file is broken (§4.6)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stamp: tuple[int, int] | None = None
        self._types = JobTypes()

    def current(self) -> JobTypes:
        try:
            st = self._path.stat()
        except FileNotFoundError:
            self._stamp, self._types = None, JobTypes()
            return self._types
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp != self._stamp:
            self._stamp = stamp
            try:
                self._types = JobTypes.model_validate_json(self._path.read_text())
            except (OSError, ValidationError, UnicodeDecodeError) as exc:
                log.error("job types rejected, keeping the last good ones: %s", type(exc).__name__)
        return self._types
