<!-- SPDX-License-Identifier: Apache-2.0 -->
# Security

## Reporting a vulnerability

Use GitHub's **private vulnerability reporting** on this repository (Security →
Report a vulnerability). Please do not open a public issue for it. There is no
bounty and no guaranteed response time; this is a small project in beta.

## What this software is allowed to do

The manager drives `docker`. The account it runs under is therefore
**root-equivalent** on the host. Treat the box as dedicated to this job.

## Defaults

| Setting | Default | If you change it |
|---|---|---|
| `host` | `127.0.0.1` | API and proxy become reachable from that network, **in plain HTTP** |
| `proxy_require_token` | `true` | anyone who can reach the proxy can use the GPU |
| `engine_bind_host` | `127.0.0.1` | llama.cpp may listen on every interface, answering around the proxy and its token |

An installation can override these with an optional `deployment` module next to
`settings.py`; environment variables win over it. A fresh checkout has none.

## Threat model

**In scope — what the software tries to stop**

- A network caller without a token using the API or, through the proxy, the GPU.
- A caller doing more than its token's scope.
- A disruptive operation by accident (confirm two-step, pinned mode).
- A truncated or unexpected model file being served (staging, sha256,
  `.safetensors`/`.gguf` only: pickle formats are refused).
- Path traversal and planted symlinks in file staging.
- Prompts and answers ending up in the manager's or proxy's logs and ledgers.

**Out of scope — what it does not protect against**

- **Anyone who can write the catalog repository.** A service definition names an
  image, volumes and environment; write access to it is root on the box. Review
  it like code, and give the box a read-only key.
- **Local users of the box.** The engine port on loopback takes no token, so any
  local process can call it, skipping the proxy's queue and any job-lane hold.
- **Service containers' own ports.** Containers use host networking. The manager
  sets `--host` only for llama.cpp profiles; what a service image listens on is
  its own configuration. Firewall the box.
- **Network observers.** There is no TLS here; tokens travel in clear unless you
  put a TLS front in front.
- **Denial of service** by an authenticated caller. The proxy bounds queue depth
  and body size; there is no rate limiting and no lockout.
- **Someone with filesystem access** rewriting the audit database: its
  append-only triggers bind the application, not the disk.

## What each credential is worth

- **`read`** sees status, telemetry, the audit ledger and **container logs**,
  which may contain prompts if the engine or service logs them. It can also make
  the box search Hugging Face and list a repository's files, using the box's
  Hugging Face token if one is configured.
- **`jobs`** additionally uses the GPU: inference through the proxy and job
  leases.
- **`operate`** can start and stop anything in the catalog, download and delete
  models, sync the catalog, move staged files in and out, and
  pass environment variables and staged files to one-shot containers. If a
  service runs a staged script, `operate` is code execution inside it.
- **`admin`** adds pinned mode and the queue mode.
- Tokens listed in `dispatch.json` may use the proxy and set the priority class
  mapped to them, without any API scope.

Tokens are random, stored only as sha256 hashes, and read on each request, so
removing an entry from `tokens.json` revokes it at once. The confirm two-step
protects against mistakes; it is not a second factor.

## Open without a token

- `GET /healthz` on the API: version, git revision, install and data paths,
  whether the data layout is complete.
- FastAPI's `/docs`, `/redoc` and `/openapi.json` on the API: the schema only.
- `GET /health`, `/v1/health` and `/dispatch/health` on the proxy.

## Listening beyond loopback

1. Keep `GPUDROME_HOST=127.0.0.1`.
2. Put a TLS-terminating reverse proxy on the same host in front of ports 8100
   and 8101 ([`examples/caddy/Caddyfile`](examples/caddy/Caddyfile)), or reach
   the box over a VPN that encrypts.
3. Do not publish the engine port or any service port. Firewall everything but
   the front.
4. Issue one token per consumer with the smallest scope that works.
5. Disable response buffering in the front, or streaming answers arrive at once.
