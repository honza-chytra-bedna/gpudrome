# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The screens' behaviour against the fake dispatcher: connect, board, bump."""

import asyncio
from pathlib import Path

import httpx
import pytest
from textual.pilot import Pilot
from textual.widgets import Button, Input, Static

from gpudrome.tui.board import BoardScreen
from gpudrome.tui.config import load_servers
from gpudrome.tui.connect import ConnectScreen
from gpudrome.tui.dialogs import Confirm, Info
from gpudrome.tui.widgets import Row, Rows
from tests.test_tui_fake import (
    TOKEN_FILE,
    URL,
    FakeServer,
    board_ready,
    home,
    make_app,
    server,
    settle,
)

__all__ = ["home"]

WIDE, MID, NARROW = (160, 45), (100, 34), (45, 40)
READ_FILE = "~/.config/gpudrome/read"


def text(screen: object, selector: str) -> str:
    return str(screen.query_one(selector, Static).render())  # type: ignore[attr-defined]


def on_screen(screen: object) -> str:
    return "\n".join(str(w.render()) for w in screen.query(Static))  # type: ignore[attr-defined]


def row(screen: BoardScreen, job_id: str) -> str:
    found = next(r for r in screen.query(Row) if r.job_id == job_id)
    return str(found.body.render())


def ahead_ids(screen: BoardScreen) -> list[str]:
    return [r.job_id for r in screen.query_one("#ahead", Rows).query(Row)]


async def select(pilot: object, screen: BoardScreen, job_id: str) -> None:
    rows = screen.query_one("#ahead", Rows)
    rows.focus()
    rows.index = ahead_ids(screen).index(job_id)
    await settle(pilot)


# -- connect ----------------------------------------------------------------------


@pytest.mark.usefixtures("home")
async def test_a_named_server_goes_straight_to_the_board() -> None:
    async with make_app(FakeServer(), server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        shown = on_screen(screen)
        assert "parallel · 2 jobs · 1 slot kept for interactive" in shown
        assert "612/1700 items" in shown
        assert "61 tok/s" in shown
        assert "Prompt search" in shown
        assert "21.4 / 24 GB" in shown
        assert "gdr box ●" in text(screen, "#top")


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize(
    ("token", "down", "word"),
    [("~/.config/gpudrome/bad", False, "wrong token"), (TOKEN_FILE, True, "unreachable")],
)
async def test_a_bad_connection_stays_on_connect(token: str, down: bool, word: str) -> None:
    fake = FakeServer()
    fake.down = {"*"} if down else set()
    async with make_app(fake, server(token)).run_test(size=MID) as pilot:
        await settle(pilot)
        screen = pilot.app.screen
        assert isinstance(screen, ConnectScreen)
        assert word in text(screen, "#status")
        assert screen.query_one("#open", Button).disabled
        await pilot.press("ctrl+o")
        await settle(pilot)
        assert isinstance(pilot.app.screen, ConnectScreen)


async def test_type_a_server_connect_save_and_open(home: Path) -> None:
    servers = home / "servers.toml"
    async with make_app(FakeServer(), servers_file=servers).run_test(size=MID) as pilot:
        await settle(pilot)
        screen = pilot.app.screen
        for field, value in (("name", "box"), ("url", URL), ("token", TOKEN_FILE)):
            screen.query_one(f"#{field}", Input).value = value
        await pilot.press("ctrl+s")
        await settle(pilot)
        assert load_servers(servers)["box"].url == URL
        assert "gdr top --server box" in text(screen, "#cli")
        screen.query_one("#go", Button).press()
        await settle(pilot)
        assert "token alice" in text(screen, "#status")
        await pilot.press("ctrl+o")
        await board_ready(pilot)


async def test_a_saved_server_can_be_picked(home: Path) -> None:
    servers = home / "servers.toml"
    servers.write_text(
        f'[servers.one]\nurl = "{URL}"\ntoken_file = "{READ_FILE}"\n'
        f'[servers.two]\nurl = "{URL}"\ntoken_file = "{TOKEN_FILE}"\n'
    )
    async with make_app(FakeServer(), servers_file=servers).run_test(size=MID) as pilot:
        await settle(pilot)
        screen = pilot.app.screen
        assert screen.query_one("#name", Input).value == "one"
        screen.query_one("#targets").focus()
        await pilot.press("down", "enter")
        assert screen.query_one("#name", Input).value == "two"


async def test_a_pasted_token_is_wiped_from_the_field(home: Path) -> None:
    fake = FakeServer()
    async with make_app(fake, servers_file=home / "none").run_test(size=MID) as pilot:
        await settle(pilot)
        field = pilot.app.screen.query_one("#token", Input)
        field.value = "gdr_" + "a" * 30
        await settle(pilot)
        assert field.value == ""
        assert "looks like a token" in text(pilot.app.screen, "#status")
        assert "gdr_" not in on_screen(pilot.app.screen)


async def test_editing_a_field_forgets_the_old_answer(home: Path) -> None:
    async with make_app(FakeServer(), servers_file=home / "none").run_test(size=MID) as pilot:
        await settle(pilot)
        screen = pilot.app.screen
        screen.query_one("#url", Input).value = URL
        screen.query_one("#token", Input).value = TOKEN_FILE
        screen.query_one("#go", Button).press()
        await settle(pilot)
        assert not screen.query_one("#open", Button).disabled
        screen.query_one("#url", Input).value = URL + "9"
        await settle(pilot)
        assert screen.query_one("#open", Button).disabled


# -- the board --------------------------------------------------------------------


@pytest.mark.usefixtures("home")
async def test_counters_only_jobs_show_no_free_text() -> None:
    fake = FakeServer()
    fake.jobs[1].update(description="must not show", ref="repo#1")
    async with make_app(fake, server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        screen.query_one("#now", Rows).focus()
        await pilot.press("down")
        await settle(pilot)
        assert "no description: counters only" in row(screen, "j-extract")
        await pilot.press("enter")
        await settle(pilot)
        assert isinstance(pilot.app.screen, Info)
        shown = on_screen(pilot.app.screen)
        assert "must not show" not in shown
        assert "repo#1" not in shown


@pytest.mark.usefixtures("home")
async def test_a_hostile_description_is_shown_as_text() -> None:
    fake = FakeServer()
    fake.jobs[0]["description"] = "[@click=app.quit]x[/] [ $y ] \\"
    async with make_app(fake, server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        assert "[@click=app.quit]x[/] [ $y ]" in row(screen, "j-tune")


@pytest.mark.usefixtures("home")
async def test_the_selection_follows_its_job_across_refreshes() -> None:
    fake = FakeServer()
    async with make_app(fake, server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        await select(pilot, screen, "j-eval")
        fake.jobs[2]["position"], fake.jobs[3]["position"] = 2, 1
        await screen.refresh_data()
        await settle(pilot)
        assert ahead_ids(screen)[1:3] == ["j-eval", "j-weekly"]
        assert screen.query_one("#ahead", Rows).job_id == "j-eval"


@pytest.mark.usefixtures("home")
async def test_a_server_from_before_the_new_api_still_shows_a_board() -> None:
    async with make_app(FakeServer(modern=False), server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        shown = on_screen(screen)
        assert "not measured yet" in shown
        assert "since opened" in shown
        assert "13:50" in shown, "the older predicted finish stands in for the ETA"
        assert not screen.query("#bump")


@pytest.mark.usefixtures("home")
async def test_a_lost_server_marks_the_board_instead_of_going_quiet() -> None:
    fake = FakeServer()
    async with make_app(fake, server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        fake.down = {"*"}
        await screen.refresh_data()
        await settle(pilot)
        assert "not refreshing" in text(screen, "#top")
        assert "not refreshing" in text(screen, "#headline")
        assert "unknown" in text(screen, "#requests")
        await pilot.press("a")
        await settle(pilot)
        assert "Queue not refreshing" in on_screen(pilot.app.screen)


@pytest.mark.usefixtures("home")
async def test_the_event_stream_refreshes_the_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live, with the poll held back: only an event can bring the change in."""
    monkeypatch.setattr("gpudrome.tui.board.POLL_S", 3600.0)
    monkeypatch.setattr("gpudrome.tui.board.RECONNECT_S", 0.05)
    monkeypatch.setattr("gpudrome.tui.board.EVENT_PAUSE_S", 0.05)
    fake = FakeServer()
    async with make_app(fake, server(), live=True).run_test(size=WIDE) as pilot:
        for _ in range(100):
            await pilot.pause(0.05)
            screen = pilot.app.screen
            following = any(r.url.params.get("follow") == "true" for r in fake.requests)
            if following and isinstance(screen, BoardScreen) and screen.board.events_live:
                break
        await pilot.pause(0.3)
        assert isinstance(screen, BoardScreen)
        fake.jobs[0]["items"]["ok"] = 999
        await pilot.pause(0.3)
        assert "612/1700" in on_screen(screen), "nothing asked yet"
        fake.kinds[3] = "bump"
        fake.events.append(3)
        for _ in range(100):
            await pilot.pause(0.05)
            if "999/1700" in on_screen(screen):
                break
        assert "999/1700" in on_screen(screen)
        assert "j-eval was bumped by alice" in text(screen, "#message")


async def _showing(pilot: Pilot[None], words: str) -> BoardScreen:
    for _ in range(100):
        await pilot.pause(0.05)
        screen = pilot.app.screen
        if isinstance(screen, BoardScreen) and words in on_screen(screen):
            return screen
    raise AssertionError(f"never showed {words!r}")


@pytest.mark.usefixtures("home")
async def test_a_hanging_feed_holds_back_no_other(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gpudrome.tui.board.POLL_S", 0.05)
    fake = FakeServer()
    asked: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dispatch/metrics":
            asked.append("metrics")
            await asyncio.sleep(3600)
        return fake.handle(request)

    app = make_app(fake, server(), live=True)
    app.transport = httpx.MockTransport(handle)
    async with app.run_test(size=WIDE) as pilot:
        screen = await _showing(pilot, "612/1700")
        fake.jobs[0]["items"]["ok"] = 700
        await _showing(pilot, "700/1700")
        assert asked == ["metrics"], "the hanging request is not piled onto"
        assert "unknown" in text(screen, "#requests")
        # Leaving with a request in the air must not break anything.
        await pilot.press("c")
        await pilot.pause(0.2)
        assert isinstance(pilot.app.screen, ConnectScreen)


# -- bump -------------------------------------------------------------------------


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize(
    ("token", "modern"), [(READ_FILE, True), (TOKEN_FILE, False)], ids=["read", "unknown-scopes"]
)
async def test_bump_does_not_exist_without_a_known_admin(token: str, modern: bool) -> None:
    fake = FakeServer(modern)
    async with make_app(fake, server(token)).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        assert not screen.query("#bump, #unbump")
        assert "bump" not in text_of_keys(screen)
        await select(pilot, screen, "j-eval")
        await pilot.press("b", "y", "u", "y")
        await settle(pilot)
        assert isinstance(pilot.app.screen, BoardScreen)
        assert fake.changes() == []
        await pilot.press("question_mark")
        await settle(pilot)
        assert "bump" not in on_screen(pilot.app.screen)


def text_of_keys(screen: BoardScreen) -> str:
    return " ".join(str(b.label) for b in screen.query("#keys Button").results(Button))


@pytest.mark.usefixtures("home")
async def test_bump_asks_first_and_a_stray_enter_changes_nothing() -> None:
    fake = FakeServer()
    async with make_app(fake, server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        assert "bump" in text_of_keys(screen)
        await select(pilot, screen, "j-eval")
        await pilot.press("b")
        await settle(pilot)
        assert isinstance(pilot.app.screen, Confirm)
        asked = on_screen(pilot.app.screen)
        assert "front of the whole queue" in asked
        assert "Running now: prompt-tune, doc-extract" in asked
        await pilot.press("enter")
        await settle(pilot)
        assert isinstance(pilot.app.screen, BoardScreen)
        assert fake.changes() == []


@pytest.mark.usefixtures("home")
async def test_bump_then_undo() -> None:
    fake = FakeServer()
    async with make_app(fake, server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        await select(pilot, screen, "j-eval")
        await pilot.press("b")
        await settle(pilot)
        pilot.app.screen.query_one("#why", Input).value = "release-gate"
        await pilot.press("y")
        await settle(pilot)
        assert fake.changes() == [("POST", "/api/gpu/jobs/j-eval/bump", {"why": "release-gate"})]
        assert ahead_ids(screen)[1] == "j-eval"
        assert "bumped · until done (cap Tue 00:20)" in row(screen, "j-eval")
        assert screen.query_one("#ahead", Rows).job_id == "j-eval"
        assert "bumped j-eval" in text(screen, "#message")
        # A second bump is refused here; undo works with the mouse.
        await pilot.press("b")
        await settle(pilot)
        assert "already bumped" in text(screen, "#message")
        await pilot.click("#unbump")
        await settle(pilot)
        await pilot.click("#yes")
        await settle(pilot)
        assert fake.changes()[-1] == ("DELETE", "/api/gpu/jobs/j-eval/bump", None)
        assert "bumped ·" not in row(screen, "j-eval")


@pytest.mark.usefixtures("home")
async def test_a_why_with_spaces_is_not_sent() -> None:
    fake = FakeServer()
    async with make_app(fake, server()).run_test(size=MID) as pilot:
        screen = await board_ready(pilot)
        await select(pilot, screen, "j-eval")
        await pilot.press("b")
        await settle(pilot)
        field = pilot.app.screen.query_one("#why", Input)
        field.focus()
        field.value = "because I said so"
        await pilot.press("enter")
        await settle(pilot)
        assert isinstance(pilot.app.screen, Confirm)
        assert "no spaces" in text(pilot.app.screen, "#why-error")
        assert fake.changes() == []


@pytest.mark.usefixtures("home")
async def test_a_counters_only_job_is_bumped_without_a_why() -> None:
    fake = FakeServer()
    fake.jobs[3]["privacy"] = "counters-only"
    async with make_app(fake, server()).run_test(size=MID) as pilot:
        screen = await board_ready(pilot)
        await select(pilot, screen, "j-eval")
        await pilot.press("b")
        await settle(pilot)
        assert not pilot.app.screen.query("#why")
        await pilot.press("y")
        await settle(pilot)
        assert fake.changes() == [("POST", "/api/gpu/jobs/j-eval/bump", {})]


@pytest.mark.usefixtures("home")
async def test_the_servers_refusal_is_shown() -> None:
    fake = FakeServer()
    async with make_app(fake, server()).run_test(size=WIDE) as pilot:
        screen = await board_ready(pilot)
        await select(pilot, screen, "j-eval")
        fake.pinned = True
        await pilot.press("b")
        await settle(pilot)
        await pilot.press("y")
        await settle(pilot)
        assert "bump failed" in text(screen, "#message")
        assert "box is pinned" in text(screen, "#message")


@pytest.mark.usefixtures("home")
async def test_on_a_phone_b_first_shows_what_it_would_bump() -> None:
    fake = FakeServer()
    async with make_app(fake, server()).run_test(size=NARROW) as pilot:
        await board_ready(pilot)
        # On the GPU column no job is in sight.
        await pilot.press("2", "b")
        await settle(pilot)
        screen = pilot.app.screen
        assert isinstance(screen, BoardScreen)
        assert screen.has_class("tab-now")
        await pilot.press("b")
        await settle(pilot)
        assert isinstance(pilot.app.screen, Confirm)


# -- layout -----------------------------------------------------------------------


@pytest.mark.usefixtures("home")
async def test_narrow_terminal_shows_one_column_and_keys_switch_it() -> None:
    async with make_app(FakeServer(), server()).run_test(size=NARROW) as pilot:
        screen = await board_ready(pilot)

        def shown() -> list[str | None]:
            return [c.id for c in screen.query(".col") if c.display]

        assert shown() == ["col-now"]
        await pilot.press("2")
        await settle(pilot)
        assert shown() == ["col-gpu"]
        assert "VRAM" in on_screen(screen.query_one("#col-gpu"))
        await pilot.click(".t-ahead")
        await settle(pilot)
        assert shown() == ["col-ahead"]
        await pilot.resize_terminal(160, 45)
        await settle(pilot)
        assert shown() == ["col-now", "col-gpu", "col-ahead"]


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize("size", [NARROW, MID, WIDE], ids=["45", "100", "160"])
@pytest.mark.parametrize(
    "keys",
    [(), ("2",), ("3",), ("3", "b"), ("a",), ("question_mark",), ("enter",), ("c",), ("t",)],
    ids=["now", "gpu", "ahead", "bump", "alerts", "help", "open", "connect", "light"],
)
async def test_nothing_leaves_the_terminal_sideways(
    size: tuple[int, int], keys: tuple[str, ...]
) -> None:
    fake = FakeServer()
    fake.warnings = ["root disk 91% full — system-only disk; " * 3]
    async with make_app(fake, server()).run_test(size=size) as pilot:
        await board_ready(pilot)
        for key in keys:
            await pilot.press(key)
            await settle(pilot)
        for widget in pilot.app.screen.query("*"):
            region = widget.region
            if region.width:
                assert region.x >= 0, widget
                assert region.right <= size[0], f"{widget} ends at column {region.right}"
