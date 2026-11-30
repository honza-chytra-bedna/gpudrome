# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Which server, and which token: ``~/.config/gpudrome/servers.toml``.

    [servers.box]
    url = "https://gpu-box.example:8443"
    token_file = "~/.config/gpudrome/token"
    metrics_url = "https://gpu-box.example:10443"  # optional

A token is only ever named by the **path** of the file that holds it: never in
this file, never as an argument, never typed into a field, never printed.
"""

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

SERVERS_FILE = Path("~/.config/gpudrome/servers.toml")
# The request lane's metrics live on the proxy, which has its own TLS front. When a
# server names no ``metrics_url``, the manager's front implies it.
MANAGER_FRONT_PORT = 8443
PROXY_FRONT_PORT = 10443

_KEYS = {"url", "token_file", "metrics_url"}
# Long enough to be a secret, and nothing in it that a path would have.
_SECRET_LEN = 24
_TOKEN_PREFIXES = ("gdr_", "lm_", "sk-", "hf_")


class ConfigError(Exception):
    """A message safe to show: it never carries a token or a file's content."""


@dataclass(frozen=True)
class Server:
    name: str
    url: str
    token_file: str
    metrics_url: str | None = None

    @property
    def metrics_base(self) -> str | None:
        if self.metrics_url:
            return self.metrics_url.rstrip("/")
        parts = urlsplit(self.url)
        if parts.port != MANAGER_FRONT_PORT or not parts.hostname:
            return None
        host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        return f"{parts.scheme}://{host}:{PROXY_FRONT_PORT}"

    @property
    def label(self) -> str:
        return self.name or urlsplit(self.url).hostname or self.url


def looks_like_token(value: str) -> bool:
    """A pasted secret where a path belongs."""
    v = value.strip()
    if v.startswith(_TOKEN_PREFIXES):
        return True
    return len(v) >= _SECRET_LEN and not any(c in v for c in "/~.\\")


def check_url(url: str) -> str:
    try:
        parts = urlsplit(url.strip())
        _ = parts.port  # raises on a port that is not a number
    except ValueError:
        raise ConfigError("the URL cannot be read") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigError("the URL must start with https:// (or http://) and name a host")
    if parts.username or parts.password:
        raise ConfigError("the URL must not carry a user or a password")
    return url.strip().rstrip("/")


def make_server(name: str, url: str, token_file: str, metrics_url: str | None = None) -> Server:
    token_file = token_file.strip()
    if not token_file:
        raise ConfigError("no token file: give the path of the file that holds the token")
    if looks_like_token(token_file):
        raise ConfigError("the token file looks like a token; give the path of a file")
    return Server(
        name=name.strip(),
        url=check_url(url),
        token_file=token_file,
        metrics_url=check_url(metrics_url) if metrics_url and metrics_url.strip() else None,
    )


def read_token(token_file: str) -> str:
    path = Path(token_file).expanduser()
    try:
        token = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise ConfigError(f"no token file at {token_file}") from None
    except (OSError, UnicodeDecodeError):
        raise ConfigError(f"cannot read the token file {token_file}") from None
    # An HTTP header takes printable ASCII; anything else would surface as an
    # exception that quotes the value.
    if not token or not all("!" <= c <= "~" for c in token):
        raise ConfigError(f"{token_file} does not hold one token on one line")
    return token


def load_servers(path: Path | None = None) -> dict[str, Server]:
    path = (path or SERVERS_FILE).expanduser()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as exc:
        # The decoder's message names a position and a rule, not the line's text.
        raise ConfigError(f"{path} is not valid TOML: {exc}") from None
    except (OSError, UnicodeDecodeError):
        raise ConfigError(f"cannot read {path}") from None
    tables = data.get("servers", {})
    if not isinstance(tables, dict) or set(data) - {"servers"}:
        raise ConfigError(f"{path} holds only [servers.<name>] tables")
    servers = {}
    for name, table in tables.items():
        if not isinstance(table, dict) or set(table) - _KEYS:
            # Not echoing the unknown key: `token = "…"` must not be printed back.
            raise ConfigError(
                f"server '{name}' in {path}: only {', '.join(sorted(_KEYS))} are allowed;"
                " a token is never stored inline"
            )
        if not all(isinstance(v, str) for v in table.values()) or "url" not in table:
            raise ConfigError(f"server '{name}' in {path}: needs url and token_file, as text")
        try:
            servers[name] = make_server(
                name, table["url"], table.get("token_file", ""), table.get("metrics_url")
            )
        except ConfigError as exc:
            raise ConfigError(f"server '{name}' in {path}: {exc}") from None
    return servers


def save_server(server: Server, path: Path | None = None) -> None:
    """Append one server. Appending keeps the file's comments, and an existing
    name is never rewritten from the screen."""
    path = (path or SERVERS_FILE).expanduser()
    if not server.name:
        raise ConfigError("give the server a name to save it")
    if server.name in load_servers(path):
        raise ConfigError(f"'{server.name}' is already in {path}; edit the file to change it")
    # A JSON string is a valid TOML basic string, for the key as for the value.
    lines = [f"[servers.{_quote(server.name)}]", f"url = {_quote(server.url)}"]
    lines.append(f"token_file = {_quote(server.token_file)}")
    if server.metrics_url:
        lines.append(f"metrics_url = {_quote(server.metrics_url)}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        before = path.read_text(encoding="utf-8") if path.exists() else ""
        gap = "" if not before else "\n" if before.endswith("\n") else "\n\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(gap + "\n".join(lines) + "\n")
    except OSError:
        raise ConfigError(f"cannot write {path}") from None


def _quote(value: str) -> str:
    if not value.isprintable():
        raise ConfigError("names, URLs and paths cannot hold control characters")
    return json.dumps(value, ensure_ascii=False)
