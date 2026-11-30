# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Pinned screens, at a phone, a split laptop and a full terminal.

After a deliberate visual change: ``uv run pytest tests/test_tui_snapshots.py
--snapshot-update``, then look at the diff before committing it.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from tests.test_tui_fake import (
    NOW,
    FakeServer,
    board_ready,
    home,
    make_app,
    server,
    settle,
)

__all__ = ["home"]

SIZES = {45: (45, 40), 100: (100, 34), 160: (160, 45)}


class Shot(NamedTuple):
    name: str
    width: int
    keys: tuple[str, ...] = ()
    scene: str = "parallel"
    keyfile: str = "token"


def scene(name: str) -> FakeServer:
    fake = FakeServer(modern=name != "old-server")
    if name == "requests":
        fake.jobs = []
    if name == "idle":
        fake.jobs, fake.live = [], {}
    if name == "exclusive":
        alone = fake.jobs[0]
        alone.update(sharing="exclusive", sealed=True, type="exclusive-eval", slots=3)
        fake.jobs = [alone, *fake.jobs[2:]]
    if name == "yielding":
        fake.jobs[0].update(state="yielding", yield_reason="preempted-by-bump")
        fake.jobs[2]["position"], fake.jobs[3]["position"] = 2, 1
        fake.jobs[3]["bump"] = {"by": "op", "at": NOW, "until": NOW + 43200, "cap_s": 43200}
        fake.warnings = ["root disk 91% full"]
    return fake


SHOTS = [
    Shot("connect-ok", 100),
    Shot("connect-ok", 45),
    Shot("connect-scope", 45, keyfile="bad"),
    Shot("board", 160),
    Shot("board", 100),
    Shot("board", 45),
    Shot("board-read-token", 100, keyfile="read"),
    Shot("tab-gpu", 45, ("2",)),
    Shot("tab-ahead", 45, ("3",)),
    Shot("bump-ask", 100, ("tab", "tab", "tab", "down", "b")),
    Shot("bump-ask", 45, ("3", "down", "b")),
    Shot("bump-done", 160, ("3", "down", "b", "y")),
    Shot("yielding", 160, scene="yielding"),
    Shot("exclusive", 100, scene="exclusive"),
    Shot("requests-only", 45, scene="requests"),
    Shot("idle", 100, scene="idle"),
    Shot("old-server", 160, scene="old-server"),
    Shot("alerts", 45, ("a",), scene="yielding"),
    Shot("light", 160, ("t",)),
]


@pytest.mark.parametrize("shot", SHOTS, ids=[f"{s.name}-{s.width}" for s in SHOTS])
def test_snapshot(home: Path, snap_compare: Callable[..., bool], shot: Shot) -> None:
    fake = scene(shot.scene)
    connect = shot.name.startswith("connect")
    token_file = f"~/.config/gpudrome/{shot.keyfile}"
    servers = home / ".config" / "gpudrome" / "servers.toml"
    servers.write_text(
        f'[servers.box]\nurl = "https://gpu-box.example:8443"\ntoken_file = "{token_file}"\n'
    )
    # The connect screen waits for the operator; a named server opens the board.
    app = make_app(fake, None if connect else server(token_file), servers_file=servers)

    async def drive(pilot: Any) -> None:
        if connect:
            await settle(pilot)
            await pilot.press("enter")
            await settle(pilot)
            return
        await board_ready(pilot)
        for key in shot.keys:
            await pilot.press(key)
            await settle(pilot)

    assert snap_compare(app, terminal_size=SIZES[shot.width], run_before=drive)
