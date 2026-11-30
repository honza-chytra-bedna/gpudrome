<!-- SPDX-License-Identifier: Apache-2.0 -->
# gpudrome

A management API and GPU dispatcher for **one GPU box** that serves local models.
It replaces "ssh in and run docker" with a token-scoped API, a CLI (`gdr`),
serving config that lives in git, and an audit ledger.

- **Declarative serving.** Profiles (llama.cpp `*.args`) and curated service
  containers live in a git repository. `gdr drift` shows what differs on the box;
  `gdr converge` applies it. Disruptive changes need a second, confirming call.
- **Model downloads** from Hugging Face: staged, sha256-verified, then promoted.
- **GPU dispatcher (beta).** A priority-aware proxy in front of llama.cpp (the
  *request lane*) and leases for long item-list jobs that yield only between
  items (the *job lane*).
- **Terminal board.** `gdr top` shows the GPU queue, load and what runs next, and
  lets an admin move a job to the front.
- **Safety.** Scoped bearer tokens, append-only audit ledger, a pinned mode that
  freezes the box, loopback binds by default.

**Status: beta.** It runs one box in daily use; the dispatcher is the newest part
and its interfaces may change. Read [SECURITY.md](SECURITY.md) before listening
on anything but loopback.

![The terminal board: running jobs, GPU load, temperature and power, and the queue ahead (simulated data)](docs/img/board.svg)

> The CLI installs twice: under the product name and as the short `gdr`. It is deliberately not
> `gd`, which Oh My Zsh's and Prezto's git plugins alias to `git diff` / `git ls-files` and would
> silently win. Without those plugins you can add the alias yourself.

## Requirements

Linux, Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker, and for GPU
serving the NVIDIA driver with the container toolkit. The account running the
manager needs to run `docker`, which makes it root-equivalent on that host.

## Install

The server is run from a checkout (see the quickstart). The CLI and the terminal
board also install on their own, on the machine you watch from:

```bash
uv tool install "gpudrome[tui]"      # or: pipx install "gpudrome[tui]"
gdr top --help
```

The board is the `tui` extra; without it every other command works, and so does
`gdr top --check`.

## Quickstart

```bash
uv sync
export GPUDROME_DATA_ROOT="$HOME/lm-data"     # default: /data
D="$GPUDROME_DATA_ROOT"
mkdir -p "$D"/{models/gguf,models/staging,checkpoints,datasets,registry,services,jobs,scratch}

# a token for yourself; it is printed once, only its hash is stored
uv run gdr token-new me --scopes admin --tokens-file "$D/registry/tokens.json"

# the desired state: start from the example, then keep it in your own git repo
cp -r examples/catalog "$D/registry/gpudrome-config"

uv run python -m gpudrome          # API on 127.0.0.1:8100
```

In a second shell:

```bash
export GPUDROME_TOKEN=...          # the token printed above
uv run gdr status
uv run gdr download <hf-repo> <file.gguf> --wait
# name that file in registry/gpudrome-config/ml-server/profiles/chat.args, then:
uv run gdr drift
uv run gdr converge
```

The request lane is its own process, so restarting the manager never cuts a
request:

```bash
GPUDROME_DATA_ROOT="$HOME/lm-data" uv run python -m gpudrome.proxy   # 127.0.0.1:8101
curl -s http://127.0.0.1:8101/v1/chat/completions \
  -H "Authorization: Bearer $GPUDROME_TOKEN" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```

## The terminal board

`gdr top` is a client of the HTTP API. It needs a server's URL and a file holding
a token: `read` to watch, `admin` to bump jobs. The token is only ever named by
the path of its file, never typed or passed as an argument.

Against the quickstart, from the checkout (`uv sync` includes Textual):

```bash
mkdir -p ~/.config/gpudrome
(umask 077; printf '%s\n' "$GPUDROME_TOKEN" > ~/.config/gpudrome/token)
uv run gdr top --url http://127.0.0.1:8100 --metrics-url http://127.0.0.1:8101 \
  --token-file ~/.config/gpudrome/token
```

Or run `gdr top` alone and fill in the connect screen; `^s` saves the server to
`~/.config/gpudrome/servers.toml`:

```toml
[servers.box]
url = "https://gpu-box.example"
token_file = "~/.config/gpudrome/token"
metrics_url = "https://gpu-box.example:8443"   # the proxy's front
```

Then `gdr top --server box`. Add `--check` to test the connection without opening
the board (exit 0 ok, 1 unreachable, 3 wrong token or scope). `metrics_url` is the
request lane's front, as laid out in
[the Caddy example](examples/caddy/Caddyfile). It may be left out only when `url`
ends in `:8443`, which implies `:10443` on the same host; otherwise the board
shows no request-lane figures. The keys are listed at the foot of the screen.

## Configuration

Environment variables, prefix `GPUDROME_`:

| Variable | Default | Meaning |
|---|---|---|
| `GPUDROME_DATA_ROOT` | `/data` | everything persistent lives under it |
| `GPUDROME_CONFIGS_DIR` | `<data root>/registry/gpudrome-config` | checkout of your catalog repository (it holds `ml-server/`) |
| `GPUDROME_HOST` | `127.0.0.1` | bind address of the API and the proxy |
| `GPUDROME_PORT` | `8100` | API port (`python -m gpudrome`) |
| `GPUDROME_PROXY_REQUIRE_TOKEN` | `true` | inference through the proxy needs a token |
| `GPUDROME_ENGINE_BIND_HOST` | `127.0.0.1` | `--host` for profiles that name none; empty to leave them alone |
| `GPUDROME_LLAMA_IMAGE` | llama.cpp `server-cuda` | engine image when desired state names none; pin a build |
| `GPUDROME_URL` | `http://127.0.0.1:8100` | where the CLI connects |
| `GPUDROME_TOKEN` | | the CLI's bearer token |

Files under `<data root>/registry/`: `tokens.json`, `dispatch.json` (request-lane
classes, slots and token → class map, optional), `jobtypes.json` (job lane,
optional), `hf.token` (gated Hugging Face repos, optional). Examples for all of
the catalog and dispatcher files are in [`examples/`](examples/).

## Scopes

| Scope | May |
|---|---|
| `read` | status, telemetry, drift, container logs, the audit ledger |
| `jobs` | `read`, plus its own GPU jobs and inference through the proxy |
| `operate` | `jobs`, plus start/stop/converge, downloads, runs, file staging |
| `admin` | everything, including pinned mode |

## Design and development

[docs/requirements.md](docs/requirements.md) is the design document; code comments
cite its section numbers.

```bash
make check     # ruff + mypy --strict + pytest
```

A release is a `v<version>` tag matching `pyproject.toml`:
[the release workflow](.github/workflows/release.yml) runs the same checks,
builds the package and publishes it to PyPI by trusted publishing (no token).

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [Apache-2.0](LICENSE).
