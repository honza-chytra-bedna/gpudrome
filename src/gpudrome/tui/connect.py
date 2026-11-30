# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The connect screen: pick a saved server or type one, check it, open the board."""

from typing import TYPE_CHECKING

from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Input, OptionList, Static

from gpudrome.tui.client import Api, Connection
from gpudrome.tui.config import (
    ConfigError,
    Server,
    load_servers,
    looks_like_token,
    make_server,
    save_server,
)
from gpudrome.tui.render import esc

if TYPE_CHECKING:
    from gpudrome.tui.app import TopApp

FIELDS = ("name", "url", "token", "metrics")
URL_HINT = "https://gpu-box.example:8443"
TOKEN_HINT = "~/.config/gpudrome/token"  # noqa: S105 — a path, shown as the example


class ConnectScreen(Screen[None]):
    app: "TopApp"
    BINDINGS = [  # noqa: RUF012 — Textual's declared class attribute
        Binding("ctrl+o", "open_board", "open board"),
        Binding("ctrl+s", "save", "save"),
        Binding("escape", "app.quit", "quit"),
    ]

    def __init__(self, server: Server | None = None, auto: bool = False) -> None:
        super().__init__()
        self.initial, self.auto = server, auto
        self.api: Api | None = None
        self.connection: Connection | None = None
        self.saved: dict[str, Server] = {}

    def compose(self) -> ComposeResult:
        yield Static("[$primary b]gpudrome[/]  [$dim]connect[/]", id="brand")
        with VerticalScroll(id="connect"):
            with Vertical(classes="panel") as targets:
                targets.border_title = "SERVERS"
                yield OptionList(id="targets")
                yield Static("", id="targets-note")
            with Vertical(classes="panel") as form:
                form.border_title = "CONNECTION"
                yield Static("Name  [$dim](only to save it)[/]", classes="label")
                yield Input(id="name", compact=True)
                yield Static("Server URL", classes="label")
                yield Input(placeholder=URL_HINT, id="url", compact=True)
                yield Static(
                    "[$dim]With https, use the host name the certificate was issued for: a"
                    " short name or an IP address may fail.[/]"
                )
                yield Static("Token file  [$dim](a path, never the token)[/]", classes="label")
                yield Input(placeholder=TOKEN_HINT, id="token", compact=True)
                yield Static(
                    "Request metrics URL  [$dim](optional; :8443 implies :10443)[/]",
                    classes="label",
                )
                yield Input(id="metrics", compact=True)
                with Horizontal(classes="buttons"):
                    yield Button("Connect ⏎", id="go", variant="primary", compact=True)
                    yield Button("Save ^s", id="save", compact=True)
                    yield Button("Open board ^o", id="open", disabled=True, compact=True)
            with Vertical(classes="panel") as status:
                status.border_title = "STATUS"
                yield Static("[$dim]○ not connected[/]", id="status")
        yield Static("", id="cli", classes="cli")

    def on_mount(self) -> None:
        self.load_targets()
        server = self.initial
        if server is None and self.saved:
            server = next(iter(self.saved.values()))
        if server is not None:
            self.fill(server)
        self.show_cli()
        self.query_one("#go" if server else "#url").focus()
        if self.auto:
            self.attempt()

    def load_targets(self) -> None:
        note = self.query_one("#targets-note", Static)
        listing = self.query_one("#targets", OptionList)
        listing.clear_options()
        try:
            self.saved = load_servers(self.app.servers_file)
        except ConfigError as exc:
            self.saved = {}
            note.update(f"[$error]{esc(str(exc))}[/]")
        else:
            note.update(
                "" if self.saved else "[$dim]none saved yet: fill in the form and press ^s[/]"
            )
        for server in self.saved.values():
            listing.add_option(f"[b]{esc(server.name)}[/]  [$dim]{esc(server.url)}[/]")
        if self.saved:
            listing.highlighted = 0
        listing.display = bool(self.saved)
        note.display = not self.saved

    def fill(self, server: Server) -> None:
        values = (server.name, server.url, server.token_file, server.metrics_url or "")
        for field, value in zip(FIELDS, values, strict=True):
            self.query_one(f"#{field}", Input).value = value

    def values(self) -> tuple[str, str, str, str]:
        name, url, token, metrics = (self.query_one(f"#{f}", Input).value for f in FIELDS)
        return name, url, token, metrics

    def show_cli(self) -> None:
        name, url, token, metrics = self.values()
        saved = self.saved.get(name)
        if saved and (saved.url, saved.token_file) == (url.rstrip("/"), token):
            command = f"--server {name}"
        else:
            command = f"--url {url or URL_HINT} --token-file {token or TOKEN_HINT}"
            if metrics:
                command += f" --metrics-url {metrics}"
        self.query_one("#cli", Static).update(f"[$dim]$[/] {esc(f'{self.app.prog} top {command}')}")

    def status(self, markup: str) -> None:
        self.query_one("#status", Static).update(markup)

    @on(OptionList.OptionSelected, "#targets")
    def picked(self, event: OptionList.OptionSelected) -> None:
        self.fill(list(self.saved.values())[event.option_index])
        self.query_one("#go", Button).focus()

    @on(Input.Changed)
    def changed(self, event: Input.Changed) -> None:
        if event.input.id == "token" and looks_like_token(event.value):
            with event.input.prevent(Input.Changed):
                event.input.value = ""
            self.forget()
            self.status(
                "[$error b]✗ that looks like a token[/]\nGive the path of a file that holds"
                " it. The field was cleared; nothing was saved."
            )
        elif self.api is not None and self.values()[1:] != self.tried:
            self.forget()
            self.status("[$dim]○ not connected[/]")
        self.show_cli()

    def forget(self) -> None:
        """An answer holds only for the fields that were asked."""
        self.workers.cancel_group(self, "connect")
        if self.api is not None:
            self.app.discard(self.api)
        self.api, self.connection = None, None
        self.query_one("#open", Button).disabled = True

    def server(self) -> Server:
        name, url, token, metrics = self.values()
        return make_server(name, url, token, metrics)

    @on(Input.Submitted)
    @on(Button.Pressed, "#go")
    def attempt(self) -> None:
        self.forget()
        try:
            api = self.app.open_api(self.server())
        except ConfigError as exc:
            self.status(f"[$error b]✗ not tried[/]\n{esc(str(exc))}")
            return
        self.api, self.tried = api, self.values()[1:]
        self.status(f"[$dim]… asking {esc(api.server.url)}[/]")
        self.check(api)

    @work(exclusive=True, group="connect")
    async def check(self, api: Api) -> None:
        found = await api.check()
        if api is not self.api:
            return
        self.connection = found
        self.status(self.describe(found))
        opener = self.query_one("#open", Button)
        opener.disabled = found.outcome != "connected"
        if found.outcome == "connected":
            opener.focus()
            if self.auto:
                self.action_open_board()
        self.auto = False

    def describe(self, found: Connection) -> str:
        detail = esc(found.detail)
        if found.outcome == "unreachable":
            return f"[$error b]✗ unreachable[/]\n{detail}\n[$dim]--check exits 1.[/]"
        if found.outcome == "wrong-scope":
            return (
                f"[$warning b]▲ wrong token or scope[/]\n{detail}\nThe board needs"
                " [b]read[/]; bumping needs [b]admin[/].\n[$dim]--check exits 3.[/]"
            )
        build = f"\nserver build {esc(found.rev)}" if found.rev else ""
        if found.scopes is None:
            who = "[$dim]The server does not say what this token may do: bump stays hidden.[/]"
        else:
            name = esc(found.token_name or "?")
            may = "You can watch and bump." if found.admin else "You can watch; bump needs admin."
            who = f"token [b]{name}[/] · {esc(', '.join(sorted(found.scopes)))}\n[$dim]{may}[/]"
        return f"[$success b]● connected[/]{build}\n{who}"

    @on(Button.Pressed, "#save")
    def action_save(self) -> None:
        try:
            server = self.server()
            save_server(server, self.app.servers_file)
        except ConfigError as exc:
            self.status(f"[$error b]✗ not saved[/]\n{esc(str(exc))}")
            return
        self.load_targets()
        self.show_cli()
        self.status(f"[$success]saved[/] {esc(server.name)}")

    @on(Button.Pressed, "#open")
    def action_open_board(self) -> None:
        if self.api is not None and self.connection and self.connection.outcome == "connected":
            self.app.open_board(self.api, self.connection)
