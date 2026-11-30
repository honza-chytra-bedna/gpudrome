# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Pinned / demo mode (requirements §4.2).

A box-level lock: while pinned, the manager refuses batch admissions,
serving-profile changes, and converges. First-class state with audited
enter/exit — this is what runs on the night of an important demo.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

UNPINNED: dict[str, Any] = {"pinned": False}


def get(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return dict(UNPINNED)
    return dict(json.loads(path.read_text()))


def set_(path: Path, *, pinned: bool, reason: str, actor: str) -> dict[str, Any]:
    state: dict[str, Any] = {
        "pinned": pinned,
        "reason": reason,
        "actor": actor,
        "ts": datetime.now(UTC).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))
    return state
