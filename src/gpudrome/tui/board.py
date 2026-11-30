# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The board: a top bar and three columns, NOW, GPU, AHEAD."""

import asyncio
from typing import TYPE_CHECKING

from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, ListView, Static

from gpudrome.tui import render
from gpudrome.tui.client import POLL_S, Api, ApiError, Connection
from gpudrome.tui.dialogs import Info, bump_dialog, unbump_dialog
from gpudrome.tui.model import Board, Job
from gpudrome.tui.widgets import Key, Row, Rows

if TYPE_CHECKING:
    from gpudrome.tui.app import TopApp

NARROW, WIDE = 72, 132
TABS = ("now", "gpu", "ahead")
FEEDS = ("queue", "gpu", "traffic")
# A burst of events (every committed item is one) costs one refresh per this.
EVENT_PAUSE_S = 1.0
RECONNECT_S, RECONNECT_MAX_S = 1.0, 30.0
ADMIN_ACTIONS = ("bump", "unbump")


class DeviceCard(Static):
    def __init__(self, index: int) -> None:
        super().__init__("", classes="panel device")
        self.index = index

    def paint(self, board: Board, when: render.When) -> None:
        gpus = board.telemetry.gpus if board.telemetry else None
        if gpus and self.index < len(gpus):
            width = self.content_region.width
            if width:
                self.border_title = f"GPU {self.index}"
                self.update(render.device(board, self.index, gpus[self.index], width, when))

    def on_resize(self) -> None:
        screen = self.screen
        if isinstance(screen, BoardScreen):
            self.paint(screen.board, screen.when())


class BoardScreen(Screen[None]):
    app: "TopApp"
    BINDINGS = [  # noqa: RUF012 — Textual's declared class attribute
        Binding("b", "bump", "bump"),
        Binding("u", "unbump", "undo bump"),
        Binding("1", "tab('now')", "now"),
        Binding("2", "tab('gpu')", "gpu"),
        Binding("3", "tab('ahead')", "ahead"),
        Binding("a", "alerts", "alerts"),
        Binding("r", "refresh", "refresh"),
        Binding("question_mark", "help", "help"),
        Binding("t", "theme", "theme"),
        Binding("c", "connection", "connection"),
        Binding("q", "app.quit", "quit"),
    ]

    def __init__(self, api: Api, connection: Connection) -> None:
        super().__init__()
        self.api, self.connection = api, connection
        self.board = Board()
        self.tab = self.app_tab = "now"
        self._painting = asyncio.Lock()
        self._fetching = asyncio.Lock()
        self._dirty = asyncio.Event()
        self._changing = False
        self._asking: set[str] = set()  # feeds with a request in flight
        # The list whose selection b, u and Enter act on.
        self._list = "ahead"

    def compose(self) -> ComposeResult:
        admin = self.connection.admin
        yield Static("", id="top")
        with Horizontal(id="tabs"):
            for i, name in enumerate(TABS, 1):
                yield Key(str(i), name.upper(), f"tab('{name}')", classes=f"tab t-{name}")
        with Horizontal(id="cols"):
            with Vertical(id="col-now", classes="col") as now:
                now.border_title = "NOW"
                yield Static("", id="headline")
                with VerticalScroll(id="now-scroll", can_focus=False):
                    yield Rows(id="now")
                    yield Static("", id="requests")
            with VerticalScroll(id="col-gpu", classes="col") as gpu:
                gpu.border_title = "GPU"
                yield Static("", id="gpu-note")
                yield Vertical(id="devices")
            with Vertical(id="col-ahead", classes="col") as ahead:
                ahead.border_title = "AHEAD"
                yield Static("", id="ahead-head")
                yield Rows(id="ahead")
                if admin:
                    with Horizontal(classes="buttons"):
                        for label, bid in (("▲ Bump  b", "bump"), ("Undo  u", "unbump")):
                            button = Button(label, id=bid, compact=True)
                            # The click must not move the focus off the list.
                            button.can_focus = False
                            yield button
        yield Static("", id="message", classes="cli")
        with Horizontal(id="keys"):
            if admin:
                yield Key("b", "bump", "bump")
            yield Key("⏎", "open", "open", classes="extra")
            yield Key("a", "alerts", "alerts")
            yield Key("c", "server", "connection")
            yield Key("?", "keys", "help")
            yield Key("q", "quit", "app.quit", classes="extra")

    async def on_mount(self) -> None:
        self.query_one("#message").display = False
        self.classify(self.app.size.width)
        self.action_tab(self.app.first_tab)
        await self.paint()
        if self.app.live:
            self.set_interval(POLL_S, self.poll)
            self.set_interval(1.0, self.paint_top)
            self.poll()
            self.follow()
            self.consume()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:  # noqa: ARG002 — Textual's signature
        # Bump exists only for a token the server says is admin.
        return action not in ADMIN_ACTIONS or self.connection.admin

    def on_resize(self, event: events.Resize) -> None:
        self.classify(event.size.width)
        self.call_after_refresh(self.paint)

    def classify(self, width: int) -> None:
        for name, hit in (
            ("narrow", width < NARROW),
            ("mid", NARROW <= width < WIDE),
            ("wide", width >= WIDE),
        ):
            self.set_class(hit, name)

    # -- data ----------------------------------------------------------------

    async def refresh_data(self) -> None:
        """Ask every feed once and show the answers."""
        await asyncio.gather(*(self._ask(feed) for feed in FEEDS))

    async def refresh_queue(self, select: str | None = None) -> None:
        # One at a time: an older answer must not overwrite a newer one.
        async with self._fetching:
            await self.api.refresh_queue(self.board)
        await self.paint(select)

    async def _ask(self, feed: str) -> None:
        if feed == "queue":
            await self.refresh_queue()
            return
        refresh = self.api.refresh_gpu if feed == "gpu" else self.api.refresh_traffic
        await refresh(self.board)
        await self.paint()

    def poll(self) -> None:
        """Each feed on its own, so a slow one holds back no other. One still
        waiting for its answer is left to finish, not restarted."""
        for feed in FEEDS:
            if feed not in self._asking:
                self._asking.add(feed)
                self.run_worker(self._poll_one(feed), group=f"poll-{feed}")

    async def _poll_one(self, feed: str) -> None:
        try:
            await self._ask(feed)
        finally:
            self._asking.discard(feed)

    @work(group="follow")
    async def follow(self) -> None:
        """Follow the event stream; each event says the queue has changed. The
        poll goes on regardless, so a broken stream only makes the board slower."""
        after, caught_up, pause = 0, False, RECONNECT_S

        def opened() -> None:
            self.board.events_live = True

        while True:
            try:
                async for event in self.api.events(after, caught_up, opened):
                    after = event.id
                    # The history already shows in the queue: only news counts.
                    if caught_up:
                        self._dirty.set()
                        said = event.announcement()
                        if said:
                            self.message(f"[$primary]▲[/] {render.esc(said)}")
                caught_up, pause = True, RECONNECT_S
            except ApiError:
                self.board.events_live = False
                pause = min(RECONNECT_MAX_S, pause * 2)
            await asyncio.sleep(pause)

    @work(group="consume")
    async def consume(self) -> None:
        while True:
            await self._dirty.wait()
            self._dirty.clear()
            await self.refresh_queue()
            await asyncio.sleep(EVENT_PAUSE_S)

    # -- showing -------------------------------------------------------------

    def when(self) -> render.When:
        return render.When(self.api.clock(), self.app.zone)

    def paint_top(self) -> None:
        self.query_one("#top", Static).update(
            render.top_bar(
                self.board,
                self.api.server.label,
                self.app.prog,
                self.when(),
                self.has_class("narrow"),
            )
        )

    def message(self, markup: str) -> None:
        line = self.query_one("#message", Static)
        line.display = True
        line.update(markup)

    async def paint(self, select: str | None = None) -> None:
        if not self.is_mounted:
            return
        async with self._painting:
            when = self.when()
            self.paint_top()
            await self._paint_now(when, select)
            await self._paint_ahead(when, select)
            await self._paint_gpu(when)
            self.sync_buttons()

    async def _paint_now(self, when: render.When, select: str | None = None) -> None:
        board = self.board
        headline = render.esc(board.headline())
        if board.stale:
            headline = f"[$error b]not refreshing[/] [$dim]last: {headline}[/]"
        elif headline == "idle":
            headline = "[$dim b]idle · no job and no request[/]"
        else:
            headline = f"[$primary b]{headline}[/]"
        self.query_one("#headline", Static).update(headline)
        now = self.query_one("#now", Rows)
        running = board.queue.running() if board.queue else []
        ids = [job.id for job in running]
        keep = select if select in ids else now.job_id
        selected = keep if keep in ids else next(iter(ids), None)
        width = self.query_one("#col-now").size.width or 40
        await now.fill(
            [(j.id, render.now_row(j, j.id == selected, width, when)) for j in running], selected
        )
        self.query_one("#requests", Static).update(render.requests_block(board))

    async def _paint_ahead(self, when: render.When, select: str | None) -> None:
        queue = self.board.queue
        next_up = queue.next_up() if queue else []
        planned = queue.planned(when.now) if queue else []
        feed = "live" if self.board.events_live else f"every {POLL_S:.0f} s"
        count = "…" if queue is None else f"{len(next_up) + len(planned)} queued"
        self.query_one("#ahead-head", Static).update(f"[$dim]{count} · updates {feed}[/]")
        items: list[tuple[str, str]] = []
        for key, title, jobs in (
            ("#next", "NEXT UP", next_up),
            ("#planned", "PLANNED · by window", planned),
        ):
            if jobs:
                items.append((key, f"[$dim b]{title}[/]"))
                items += [(j.id, render.ahead_row(j, when)) for j in jobs]
        await self.query_one("#ahead", Rows).fill(items, select)

    async def _paint_gpu(self, when: render.When) -> None:
        telemetry = self.board.telemetry
        gpus = (telemetry.gpus if telemetry else None) or ()
        holder = self.query_one("#devices", Vertical)
        cards = list(holder.query(DeviceCard))
        if len(cards) != len(gpus):
            await holder.remove_children()
            cards = [DeviceCard(i) for i in range(len(gpus))]
            await holder.mount_all(cards)
        for card in cards:
            card.paint(self.board, when)
        note = self.query_one("#gpu-note", Static)
        note.display = not gpus
        if "telemetry" in self.board.errors:
            note.update(f"[$warning]{render.esc(self.board.errors['telemetry'])}[/]")
        else:
            waiting = "…" if telemetry is None else "the server reports no GPU"
            note.update(f"[$dim]{waiting}[/]")

    # -- selection -----------------------------------------------------------

    def selected(self) -> Job | None:
        job_id = self.query_one(f"#{self._list}", Rows).job_id
        return self.board.queue.find(job_id) if self.board.queue and job_id else None

    def sync_buttons(self) -> None:
        if self.connection.admin:
            job = self.selected()
            self.query_one("#bump", Button).disabled = job is None or job.bump_refusal() is not None
            self.query_one("#unbump", Button).disabled = job is None or job.bump is None

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        if isinstance(event.widget, Rows) and event.widget.id:
            self._list = event.widget.id
            self.sync_buttons()

    @on(ListView.Highlighted, "#now")
    async def now_moved(self) -> None:
        # Under the lock: a rebuild in progress also moves the highlight.
        if not self._painting.locked():
            async with self._painting:
                await self._paint_now(self.when())
        self.sync_buttons()

    @on(ListView.Highlighted, "#ahead")
    def ahead_moved(self) -> None:
        self.sync_buttons()

    @on(ListView.Selected)
    def opened(self, event: ListView.Selected) -> None:
        # In NOW a first click on another row only expands it; Enter opens.
        if event.list_view.id == "ahead" and isinstance(event.item, Row):
            self._list = "ahead"
            self.action_open()

    # -- actions -------------------------------------------------------------

    def action_open(self) -> None:
        job = self.selected()
        if job:
            self.app.push_screen(Info(job.id, render.job_detail(job, self.when())))

    @on(Button.Pressed)
    async def pressed(self, event: Button.Pressed) -> None:
        if isinstance(event.button, Key):
            await self.run_action(event.button.action_name)
        elif event.button.id in ADMIN_ACTIONS:
            await self.run_action(event.button.id)

    def _target(self) -> Job | None:
        if self.has_class("narrow") and self.tab != self._list:
            self.action_tab(self._list)
            return None  # show what b or u would act on first
        return self.selected()

    def action_bump(self) -> None:
        job = self._target()
        if job is None or self._changing or self.board.queue is None:
            return
        refusal = job.bump_refusal()
        if refusal:
            self.message(f"[$warning]not bumped:[/] {refusal}")
            return

        def answered(why: str | None) -> None:
            if why is not None:
                self.change(job.id, why)

        self.app.push_screen(bump_dialog(job, self.board.queue), answered)

    def action_unbump(self) -> None:
        job = self._target()
        if job is None or self._changing:
            return
        if job.bump is None:
            self.message("[$warning]nothing to undo:[/] that job is not bumped")
            return

        def answered(confirmed: str | None) -> None:
            if confirmed is not None:
                self.change(job.id, None)

        self.app.push_screen(unbump_dialog(job), answered)

    @work(group="change")
    async def change(self, job_id: str, why: str | None) -> None:
        """Bump (*why* given, maybe empty) or un-bump (None), once confirmed."""
        done, verb = ("bumped", "bump") if why is not None else ("bump undone", "undo")
        self._changing = True
        self.message(f"[$dim]{verb} {render.esc(job_id)} …[/]")
        try:
            if why is None:
                await self.api.unbump(job_id)
            else:
                await self.api.bump(job_id, why)
        except ApiError as exc:
            self.message(f"[$error b]{verb} failed[/] {render.esc(job_id)}: {render.esc(str(exc))}")
        else:
            self.message(f"[$success]{done}[/] {render.esc(job_id)}")
        finally:
            self._changing = False
        await self.refresh_queue(select=job_id)

    def action_tab(self, name: str) -> None:
        self.remove_class(f"tab-{self.tab}")
        self.tab = name
        self.add_class(f"tab-{name}")
        for key in self.query(".tab"):
            key.set_class(key.has_class(f"t-{name}"), "cur")
        if name == "gpu":
            self.query_one("#col-gpu").focus()
        else:
            self.query_one(f"#{name}", Rows).focus()
        self.call_after_refresh(self.paint)

    async def action_refresh(self) -> None:
        self.poll()

    def action_alerts(self) -> None:
        body = render.alert_list(self.board.alerts(self.app.zone))
        self.app.push_screen(Info("ALERTS", body))

    def action_help(self) -> None:
        keys = [
            ("↑ ↓ / j k", "move in a column"),
            ("tab", "next column"),
            ("1 2 3", "NOW, GPU, AHEAD"),
            ("⏎", "open the job"),
        ]
        if self.connection.admin:
            keys += [("b", "bump the selected job"), ("u", "undo its bump")]
        keys += [
            ("a", "alerts"),
            ("r", "refresh now"),
            ("c", "connection"),
            ("t", "day / night theme"),
            ("q", "quit"),
        ]
        self.app.push_screen(Info("KEYS", "\n".join(f"{k:<12}{what}" for k, what in keys)))

    def action_theme(self) -> None:
        self.app.toggle_theme()

    def action_connection(self) -> None:
        self.app.open_connect(self.api.server)
