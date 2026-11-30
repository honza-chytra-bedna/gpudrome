# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Append-only audit ledger (requirements §4.4).

Every mutating call lands here: actor, action, detail, outcome. Immutable at
the DB level — sqlite triggers abort UPDATE/DELETE even for the owner (the
database, not the application, enforces append-only).
"""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL,
    outcome TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
"""


def record(db: Path, actor: str, action: str, detail: dict[str, Any], outcome: str) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as conn:
        conn.executescript(_SCHEMA)
        conn.execute(
            "INSERT INTO audit (ts, actor, action, detail, outcome) VALUES (?, ?, ?, ?, ?)",
            (datetime.now(UTC).isoformat(), actor, action, json.dumps(detail), outcome),
        )


def tail(db: Path, limit: int = 50) -> list[dict[str, Any]]:
    if not db.is_file():
        return []
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT ts, actor, action, detail, outcome FROM audit ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
