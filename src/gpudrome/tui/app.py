# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The Textual application: which screen is up, and the API clients' lifetime."""

import time
from collections.abc import Callable
from datetime import tzinfo
from pathlib import Path

import httpx
from textual.app import App

from gpudrome.tui.board import BoardScreen
from gpudrome.tui.client import Api, Connection
from gpudrome.tui.config import Server
from gpudrome.tui.connect import ConnectScreen
from gpudrome.tui.theme import DARK, LIGHT


class TopApp(App[None]):
    CSS_PATH = "board.tcss"
    TITLE = "gpudrome"
    ENABLE_COMMAND_PALETTE = False

    def __init__(  # noqa: PLR0913 — what the command line and the tests set
        self,
        prog: str,
        server: Server | None = None,
        *,
        servers_file: Path | None = None,
        theme: str = "dark",
        first_tab: str = "now",
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
        zone: tzinfo | None = None,
        live: bool = True,
    ) -> None:
        super().__init__()
        self.prog, self.server = prog, server
        self.servers_file = servers_file
        self.first_theme, self.first_tab = theme, first_tab
        self.transport, self.clock, self.zone = transport, clock, zone
        # False: no timers and no event stream; a test asks for each refresh.
        self.live = live
        self._apis: set[Api] = set()

    def get_theme_variable_defaults(self) -> dict[str, str]:
        # the stylesheet is parsed before our theme is registered
        return dict(DARK.variables)

    def on_mount(self) -> None:
        self.register_theme(DARK)
        self.register_theme(LIGHT)
        self.theme = LIGHT.name if self.first_theme == "light" else DARK.name
        # A server named on the command line is tried at once and opens the board.
        self.push_screen(ConnectScreen(self.server, auto=self.server is not None))

    async def on_unmount(self) -> None:
        for api in list(self._apis):
            await api.close()
        self._apis.clear()

    def open_api(self, server: Server) -> Api:
        api = Api.open(server, self.transport, self.clock)
        self._apis.add(api)
        return api

    def discard(self, api: Api) -> None:
        if api in self._apis:
            self._apis.remove(api)
            self.run_worker(api.close(), group="close")

    def open_board(self, api: Api, connection: Connection) -> None:
        self.switch_screen(BoardScreen(api, connection))

    def open_connect(self, server: Server) -> None:
        screen = self.screen
        if isinstance(screen, BoardScreen):
            # First stop whatever is asking, then close what it asks through.
            self.workers.cancel_node(screen)
            self.discard(screen.api)
        self.switch_screen(ConnectScreen(server))

    def toggle_theme(self) -> None:
        self.theme = LIGHT.name if self.theme == DARK.name else DARK.name
