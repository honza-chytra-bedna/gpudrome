# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The ``top`` subcommand. ``--check`` needs no Textual; the board does.

Exit codes: 0 ok, 1 unreachable, 2 usage or a missing piece, 3 wrong token or
scope.
"""

import argparse
import asyncio
import sys

from gpudrome.tui.client import Api
from gpudrome.tui.config import ConfigError, Server, load_servers, make_server

EXIT_USAGE = 2


def add_arguments(parser: argparse.ArgumentParser) -> None:
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--server", metavar="NAME", help="a server saved in servers.toml")
    where.add_argument("--url", help="a server's URL (with --token-file)")
    parser.add_argument(
        "--token-file",
        metavar="PATH",
        help="path of the file holding the token; the token is never an argument",
    )
    parser.add_argument(
        "--metrics-url", metavar="URL", help="the request lane's metrics (with --url)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check the connection and exit: 0 ok, 1 unreachable, 3 wrong token or scope",
    )
    parser.add_argument(
        "--tab",
        choices=["now", "gpu", "ahead"],
        default="now",
        help="column shown first on a narrow terminal",
    )
    parser.add_argument("--theme", choices=["dark", "light"], default="dark")


def resolve(args: argparse.Namespace) -> Server | None:
    """The server the command line names, if it names one. Raises ``ConfigError``."""
    if args.url:
        if not args.token_file:
            raise ConfigError("--url needs --token-file")
        return make_server("", args.url, args.token_file, args.metrics_url)
    if args.token_file or args.metrics_url:
        raise ConfigError("--token-file and --metrics-url go with --url")
    servers = load_servers()
    if args.server:
        if args.server not in servers:
            known = ", ".join(sorted(servers)) or "none saved"
            raise ConfigError(f"no server '{args.server}' in servers.toml ({known})")
        return servers[args.server]
    if args.check:
        if len(servers) != 1:
            raise ConfigError("--check needs --server, or --url and --token-file")
        return next(iter(servers.values()))
    return None


async def check(server: Server) -> int:
    api = Api.open(server)
    try:
        found = await api.check()
    finally:
        await api.close()
    scopes = "" if found.scopes is None else f", scopes {','.join(sorted(found.scopes))}"
    print(
        f"{found.outcome}: {server.url} (token file {server.token_file}{scopes})"
        + ("" if found.outcome == "connected" else f" - {found.detail}")
    )
    return found.exit_code


def run(args: argparse.Namespace, prog: str) -> int:
    try:
        server = resolve(args)
        if args.check and server is not None:
            return asyncio.run(check(server))
    except ConfigError as exc:
        print(f"{prog} top: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        from gpudrome.tui.app import TopApp  # noqa: PLC0415 — Textual is optional
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "textual":
            raise
        print(
            f"{prog} top needs Textual: install this package with its 'tui' extra"
            " (in a checkout: uv sync --extra tui)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    TopApp(prog, server, theme=args.theme, first_tab=args.tab).run()
    return 0
