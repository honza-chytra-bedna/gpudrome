# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The job lane's state and ledger, in one sqlite file.

One file on purpose: an item's commit, the lease's row and the ledger event are
one transaction, so a process killed mid-commit leaves all of it or none of it.
It is not the request lane's ``dispatch.db`` because a long write here must never
make the proxy's admission row wait.

The schema is the privacy boundary: item ids are stored only as keyed hashes, a
committed item cannot be rewritten, the ledger is append-only, and there is no
free-text column for a name, a path or a result. The one exception is a job's
optional description: its own mutable table, never the ledger, and refused
for counters-only jobs.
"""

import hashlib
import hmac
import secrets
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    type TEXT NOT NULL,
    state TEXT NOT NULL,
    class TEXT NOT NULL,
    priority INTEGER NOT NULL,
    exclusive INTEGER NOT NULL,
    sealed INTEGER NOT NULL,
    privacy TEXT NOT NULL,
    items_total INTEGER,
    ref TEXT,
    spec TEXT NOT NULL,
    image_id TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    waiting_since REAL NOT NULL,
    polled_at REAL,
    wait_reason TEXT,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS leases (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    secret_sha256 TEXT NOT NULL,
    state TEXT NOT NULL,
    slots INTEGER NOT NULL,
    granted_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    yield_reason TEXT,
    yield_at REAL,
    ended_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS leases_one_live_per_job ON leases (job_id)
    WHERE state IN ('draining', 'active');
CREATE TABLE IF NOT EXISTS items (
    job_id TEXT NOT NULL,
    item TEXT NOT NULL,
    lease_id TEXT NOT NULL,
    state TEXT NOT NULL,
    claimed_at REAL NOT NULL,
    committed_at REAL,
    duration_s REAL,
    concurrency INTEGER,
    tokens_in INTEGER,
    tokens_out INTEGER,
    PRIMARY KEY (job_id, item)
);
CREATE INDEX IF NOT EXISTS items_by_job_state ON items (job_id, state);
CREATE INDEX IF NOT EXISTS items_claimed_by_lease ON items (lease_id) WHERE state = 'claimed';
CREATE INDEX IF NOT EXISTS items_by_commit ON items (committed_at);
CREATE INDEX IF NOT EXISTS items_by_job_commit ON items (job_id, committed_at);
CREATE TRIGGER IF NOT EXISTS items_committed_no_update BEFORE UPDATE ON items
WHEN OLD.state != 'claimed' BEGIN SELECT RAISE(ABORT, 'a committed item is final'); END;
CREATE TRIGGER IF NOT EXISTS items_committed_no_delete BEFORE DELETE ON items
WHEN OLD.state != 'claimed' BEGIN SELECT RAISE(ABORT, 'a committed item is final'); END;
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event TEXT NOT NULL,
    job_id TEXT,
    lease_id TEXT,
    reason TEXT,
    actor TEXT,
    cap_s REAL
);
CREATE TABLE IF NOT EXISTS bumps (
    job_id TEXT PRIMARY KEY,
    actor TEXT NOT NULL,
    at REAL NOT NULL,
    until REAL NOT NULL,
    cap_s REAL NOT NULL,
    why TEXT
);
CREATE TABLE IF NOT EXISTS descriptions (job_id TEXT PRIMARY KEY, text TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'job ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'job ledger is append-only'); END;
"""

# Columns the ledger gained after it first shipped. Adding one rewrites no row, so
# the append-only triggers stay as they are.
_ADDED_EVENT_COLUMNS = {"actor": "TEXT", "cap_s": "REAL"}

LOCK_TIMEOUT_S = 10.0
LIVE = "('draining', 'active')"

Row = dict[str, Any]


class Tx:
    """One open transaction."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def all(self, sql: str, *args: object) -> list[Row]:
        return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def one(self, sql: str, *args: object) -> Row | None:
        rows = self.all(sql, *args)
        return rows[0] if rows else None

    def run(self, sql: str, *args: object) -> None:
        self._conn.execute(sql, args)

    def insert(self, table: str, row: Row) -> None:
        columns = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        # Table and column names are literals from this package, never input.
        self._conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", row)  # noqa: S608

    def event(  # noqa: PLR0913 — one ledger row's columns
        self,
        ts: float,
        event: str,
        job_id: str | None = None,
        lease_id: str | None = None,
        reason: str | None = None,
        *,
        actor: str | None = None,
        cap_s: float | None = None,
    ) -> None:
        self.insert(
            "events",
            {
                "ts": ts,
                "event": event,
                "job_id": job_id,
                "lease_id": lease_id,
                "reason": reason,
                "actor": actor,
                "cap_s": cap_s,
            },
        )

    def meta(self, key: str) -> str | None:
        row = self.one("SELECT value FROM meta WHERE key = ?", key)
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        self.run(
            "INSERT INTO meta (key, value) VALUES (?, ?)"
            " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            key,
            value,
        )

    def item_key(self, job_id: str, item: str) -> str:
        """What is stored for an item id: a keyed hash, so a worker that names its
        items after files leaks nothing into the database."""
        salt = self.meta("item_salt")
        if salt is None:
            salt = secrets.token_hex(32)
            self.set_meta("item_salt", salt)
        message = f"{job_id}\x00{item}".encode("utf-8", "surrogatepass")
        return hmac.new(bytes.fromhex(salt), message, hashlib.sha256).hexdigest()


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._ready = False
        self._setup = threading.Lock()

    def _prepare(self, conn: sqlite3.Connection) -> None:
        with self._setup:
            if self._ready:
                return
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            have = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
            for name, kind in _ADDED_EVENT_COLUMNS.items():
                if name not in have:
                    conn.execute(f"ALTER TABLE events ADD COLUMN {name} {kind}")
            self._ready = True

    def scrub(self) -> None:
        """Fold the write-ahead log into the database and empty it, so erased text
        does not live on there. Best effort while another reader is open."""
        with closing(sqlite3.connect(self.path, timeout=LOCK_TIMEOUT_S)) as conn:
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    @contextmanager
    def tx(self) -> Iterator[Tx]:
        """All of it or none of it. ``BEGIN IMMEDIATE`` takes the write lock up
        front, so two workers cannot both read "unclaimed"."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(
            sqlite3.connect(self.path, timeout=LOCK_TIMEOUT_S, isolation_level=None)
        ) as conn:
            conn.row_factory = sqlite3.Row
            # Overwrite deleted content: a description must be erasable.
            conn.execute("PRAGMA secure_delete=ON")
            if not self._ready:
                self._prepare(conn)
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield Tx(conn)
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
