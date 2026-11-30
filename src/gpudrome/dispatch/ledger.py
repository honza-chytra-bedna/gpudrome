# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Append-only dispatch ledger: one row per admission.

Same trigger trick as the audit ledger. The schema is the privacy boundary:
there is no free-text column a prompt, a path or a header could land in.
"""

import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS admissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    class TEXT NOT NULL,
    priority INTEGER NOT NULL,
    wait_ms INTEGER NOT NULL,
    active INTEGER NOT NULL,
    slots INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS admissions_no_update BEFORE UPDATE ON admissions
BEGIN SELECT RAISE(ABORT, 'dispatch ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS admissions_no_delete BEFORE DELETE ON admissions
BEGIN SELECT RAISE(ABORT, 'dispatch ledger is append-only'); END;
"""

# A locked database may delay an admitted request by at most this long.
LOCK_TIMEOUT_S = 1.0


@dataclass(frozen=True)
class Admission:
    cls: str
    priority: int
    wait_ms: int
    # Occupancy at the moment of admission, this request included.
    active: int
    slots: int


def record_admission(db: Path, admission: Admission) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db, timeout=LOCK_TIMEOUT_S)) as conn, conn:
        conn.executescript(_SCHEMA)
        conn.execute(
            "INSERT INTO admissions (ts, class, priority, wait_ms, active, slots)"
            " VALUES (:ts, :cls, :priority, :wait_ms, :active, :slots)",
            {"ts": datetime.now(UTC).isoformat(), **asdict(admission)},
        )


def tail(db: Path, limit: int = 50) -> list[dict[str, Any]]:
    if not db.is_file():
        return []
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT ts, class, priority, wait_ms, active, slots FROM admissions"
            " ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
