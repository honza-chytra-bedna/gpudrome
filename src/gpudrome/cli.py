# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""``gdr`` — the gpudrome CLI (requirements §4.5): replaces ssh+curl.

Config via env: ``GPUDROME_URL`` (default: ``Settings.cli_url``) and
``GPUDROME_TOKEN``. ``gdr token-new`` is local (writes the hashed entry
into a tokens.json; run it on the box or against a mounted registry).
"""

import argparse
import hashlib
import importlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from gpudrome.auth import hash_token
from gpudrome.settings import DEFAULT_KIND, MODEL_KINDS, Settings

# Overridden per run by GPUDROME_URL.
DEFAULT_URL = Settings().cli_url


def _no_tui(_args: argparse.Namespace) -> int:
    print("the terminal board is not installed: install the [tui] extra", file=sys.stderr)
    return 2


def _client() -> httpx.Client:
    headers = {}
    token = os.environ.get("GPUDROME_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(
        base_url=os.environ.get("GPUDROME_URL", DEFAULT_URL),
        headers=headers,
        # Generous read timeout: converge runs docker synchronously and a cold
        # image start can exceed 10s (bit us live on the first whisperx start).
        timeout=httpx.Timeout(120.0, connect=5.0),
    )


def _show(data: Any) -> None:
    print(json.dumps(data, indent=2))


def _get(path: str) -> int:
    with _client() as client:
        resp = client.get(path)
    _show(resp.json())
    return 0 if resp.is_success else 1


def _post_two_step(
    path: str, body: dict[str, Any] | None, *, yes: bool, method: str = "POST"
) -> int:
    """Mutate with the confirm two-step: on 409, optionally auto-confirm.

    A 409 is not always the two-step — ``delete`` also 409s when a profile
    still references the model, and that one has no ``confirm`` to echo back.
    """
    with _client() as client:
        first = client.request(method, path, json=body)
        if first.status_code != httpx.codes.CONFLICT:
            _show(first.json())
            return 0 if first.is_success else 1
        detail = first.json()["detail"]
        if not isinstance(detail, dict) or "confirm" not in detail:
            _show(detail)
            return 1
        if not yes:
            _show(detail)
            print("dry-run: re-run with --yes to confirm", file=sys.stderr)
            return 1
        second = client.request(method, path, json=body, headers={"X-Confirm": detail["confirm"]})
    _show(second.json())
    return 0 if second.is_success else 1


# Exit code for "the answer is clean, but the reference behind it is not".
# Distinct from 1 (request failed) so scripts can branch on it.
EXIT_STALE_REFERENCE = 2


def _warn_if_stale(cat: dict[str, Any] | None) -> bool:
    """Print the catalog warning banner. Returns True when the reference is stale.

    This exists because an empty drift plan used to be indistinguishable from
    "matches the repo": on 2026-07-27 drift reported empty while the box served
    a profile three commits behind origin. The plan was right; the reference
    was not.
    """
    if not cat or not cat.get("stale"):
        return False
    where = f"{cat.get('rev') or '?'} on {cat.get('branch') or '?'}"
    print(f"\n  ⚠ catalog {where} — {cat.get('reason')}", file=sys.stderr)
    for path in cat.get("dirty_paths") or []:
        print(f"      {path}", file=sys.stderr)
    if cat.get("fetched_at"):
        print(f"      last fetched: {cat['fetched_at']}", file=sys.stderr)
    print(
        "    this plan compares against a stale reference; run `gdr sync`",
        file=sys.stderr,
    )
    return True


def cmd_drift(_args: argparse.Namespace) -> int:
    """Drift, with the provenance of what it was compared against."""
    with _client() as client:
        resp = client.get("/api/drift")
    body = resp.json()
    _show(body)
    if not resp.is_success:
        return 1
    stale = _warn_if_stale(body.get("catalog"))
    return EXIT_STALE_REFERENCE if stale else 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Re-hash the model store and report drift from the registry.

    Says it is working first: hashing a 12B takes ~30 s, and a silent CLI for
    half a minute reads as a hang.
    """
    params: dict[str, Any] = {}
    if args.backfill:
        params["backfill"] = "true"
    if args.name:
        params["name"] = args.name
    print("hashing models — roughly 30s per multi-GB file", file=sys.stderr)
    with _client() as client:
        resp = client.post("/api/models/verify", params=params)
    _show(resp.json())
    return 0 if resp.is_success else 1


def cmd_sync(_args: argparse.Namespace) -> int:
    """Pull the catalog from git — replaces the old rsync-from-dev-server step."""
    with _client() as client:
        resp = client.post("/api/catalog/sync")
    body = resp.json()
    _show(body)
    if not resp.is_success:
        return 1
    if body.get("changed"):
        print(
            f"\n  catalog {body['before']['rev']} -> {body['after']['rev']}"
            "\n  nothing is serving differently yet — run `gdr drift`, then `gdr converge`",
            file=sys.stderr,
        )
    return 0


def cmd_pin(args: argparse.Namespace) -> int:
    body = {"pinned": args.state == "on", "reason": args.reason}
    return _post_two_step("/api/pinned", body, yes=args.yes)


def cmd_converge(args: argparse.Namespace) -> int:
    return _post_two_step("/api/converge", None, yes=args.yes)


def cmd_start(args: argparse.Namespace) -> int:
    with _client() as client:
        resp = client.post(f"/api/instances/{args.profile}/start")
    _show(resp.json())
    return 0 if resp.is_success else 1


def cmd_stop(args: argparse.Namespace) -> int:
    return _post_two_step(f"/api/instances/{args.profile}/stop", None, yes=args.yes)


EXIT_TIMEOUT = 124  # same as timeout(1): the wait gave up, the run did not stop


def _parse_env(pairs: list[str]) -> dict[str, str] | None:
    env: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            print(f"--env wants K=V, got {pair!r}", file=sys.stderr)
            return None
        env[key] = value
    return env


def cmd_run(args: argparse.Namespace) -> int:
    """Start a one-shot service; with --wait, return ITS exit code.

    ``--timeout`` bounds the wait only. On expiry the run is left going (exit
    124) rather than killed: ending a GPU job is ``gdr stop``'s call, with its
    own confirm, not a side effect of a client giving up.
    """
    env = _parse_env(args.env)
    if env is None:
        return 2
    with _client() as client:
        resp = client.post(f"/api/instances/{args.service}/run", json={"env": env})
    body = resp.json()
    if not resp.is_success:
        _show(body)
        return 1
    if not args.wait:
        _show(body)
        print(f"\n  follow with: gdr logs {args.service} --tail 50", file=sys.stderr)
        return 0
    deadline = time.monotonic() + args.timeout if args.timeout else None
    while True:
        with _client() as client:
            resp = client.get(f"/api/instances/{args.service}")
        if not resp.is_success:
            _show(resp.json())
            return 1
        inst = resp.json()
        if inst["state"] != "running":
            _show(inst)
            code = inst.get("exit_code")
            return code if isinstance(code, int) else 1
        if deadline is not None and time.monotonic() >= deadline:
            _show(inst)
            print(
                f"  still running after {args.timeout}s; `gdr stop {args.service}` ends it",
                file=sys.stderr,
            )
            return EXIT_TIMEOUT
        time.sleep(POLL_S)


def cmd_logs(args: argparse.Namespace) -> int:
    with _client() as client:
        resp = client.get(f"/api/instances/{args.service}/logs", params={"tail": args.tail})
    if not resp.is_success:
        _show(resp.json())
        return 1
    body = resp.json()
    sys.stdout.write(body["logs"])
    if body["truncated"]:
        print("\n  (truncated to the last 1 MB)", file=sys.stderr)
    return 0


def _split_spike(ref: str) -> tuple[str, str]:
    """``spike/path/to/file`` -> (spike, path); a bare ``spike`` has path ''."""
    spike, _, rel = ref.partition("/")
    return spike, rel


def _file_url(spike: str, rel: str) -> str:
    return f"/api/spikes/{quote(spike, safe='')}/file?path={quote(rel, safe='')}"


def cmd_put(args: argparse.Namespace) -> int:
    local = Path(args.local)
    if not local.is_file():
        print(f"not a file: {local}", file=sys.stderr)
        return 2
    spike, rel = _split_spike(args.dest)
    if not rel or rel.endswith("/"):
        rel += local.name  # `spike` or `spike/dir/` -> keep the file's own name
    with local.open("rb") as fh, _client() as client:
        resp = client.put(
            _file_url(spike, rel),
            content=fh,
            headers={"Content-Length": str(local.stat().st_size)},
        )
    body = resp.json()
    _show(body)
    if resp.is_success and body.get("sha256") != _sha256(local):
        print("  uploaded, but the server's sha256 differs from the local file", file=sys.stderr)
        return 1
    return 0 if resp.is_success else 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_get(args: argparse.Namespace) -> int:
    spike, rel = _split_spike(args.source)
    if not rel:
        print("name a file: <spike>/<path>", file=sys.stderr)
        return 2
    dest = Path(args.local)
    if dest.is_dir():
        dest = dest / Path(rel).name
    part = dest.with_name(dest.name + ".part")
    with _client() as client, client.stream("GET", _file_url(spike, rel)) as resp:
        if not resp.is_success:
            resp.read()
            _show(resp.json())
            return 1
        expected = resp.headers.get("X-Content-SHA256", "")
        with part.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    if _sha256(part) != expected:
        part.unlink()
        print("download does not match the server's sha256; discarded", file=sys.stderr)
        return 1
    part.replace(dest)
    _show({"path": f"{spike}/{rel}", "saved": str(dest), "sha256": expected})
    return 0


def cmd_ls(args: argparse.Namespace) -> int:
    spike, rel = _split_spike(args.target)
    path = f"/api/spikes/{quote(spike, safe='')}/files"
    return _get(path + (f"?path={quote(rel, safe='')}" if rel else ""))


def cmd_search(args: argparse.Namespace) -> int:
    return _get(f"/api/models/search?q={args.query}&limit={args.limit}")


def cmd_files(args: argparse.Namespace) -> int:
    kind = "" if args.kind == DEFAULT_KIND else f"&kind={args.kind}"
    return _get(f"/api/models/files?repo={args.repo}{kind}")


POLL_S = 3.0


def cmd_download(args: argparse.Namespace) -> int:
    with _client() as client:
        resp = client.post(
            "/api/models/download",
            json={"repo": args.repo, "filename": args.filename, "kind": args.kind},
        )
    body = resp.json()
    if not resp.is_success:
        _show(body)
        return 1
    if not args.wait:
        _show(body)
        print(f"\n  job {body['id']} — follow with: gdr job {body['id']}", file=sys.stderr)
        return 0
    return _follow(str(body["id"]))


def _follow(job_id: str) -> int:
    """Poll a job to completion, reporting progress on stderr so stdout stays
    the machine-readable final record."""
    while True:
        with _client() as client:
            resp = client.get(f"/api/jobs/{job_id}")
        if not resp.is_success:
            _show(resp.json())
            return 1
        job = resp.json()
        if job["state"] in ("done", "error", "cancelled", "interrupted"):
            _show(job)
            return 0 if job["state"] == "done" else 1
        done_gb = (job.get("downloaded_bytes") or 0) / 1e9
        total_gb = (job.get("size_bytes") or 0) / 1e9
        print(
            f"  {job['state']}: {job.get('progress_pct', 0)}% ({done_gb:.2f}/{total_gb:.2f} GB)",
            file=sys.stderr,
        )
        time.sleep(POLL_S)


def cmd_job(args: argparse.Namespace) -> int:
    return _follow(args.job_id) if args.wait else _get(f"/api/jobs/{args.job_id}")


def cmd_cancel(args: argparse.Namespace) -> int:
    with _client() as client:
        resp = client.post(f"/api/jobs/{args.job_id}/cancel")
    _show(resp.json())
    return 0 if resp.is_success else 1


def cmd_rm(args: argparse.Namespace) -> int:
    return _post_two_step(f"/api/models/{args.name}", None, yes=args.yes, method="DELETE")


def cmd_token_new(args: argparse.Namespace) -> int:
    path = Path(args.tokens_file)
    entries = json.loads(path.read_text()) if path.is_file() else []
    token = secrets.token_urlsafe(32)
    entries.append(
        {"name": args.name, "token_sha256": hash_token(token), "scopes": args.scopes.split(",")}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2))
    print(f"token for '{args.name}' (shown ONCE, only the hash is stored):\n{token}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gdr", description="gpudrome CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, path in (
        ("status", "/api/status"),
        ("telemetry", "/api/telemetry"),
        ("models", "/api/models"),
        ("profiles", "/api/profiles"),
        ("audit", "/api/audit"),
        ("health", "/healthz"),
        ("ps", "/api/instances"),
        ("engine", "/api/engine"),
        ("services", "/api/services"),
        ("jobs", "/api/jobs"),
        ("staging", "/api/models/staging"),
    ):
        p = sub.add_parser(name)
        p.set_defaults(func=lambda _a, _p=path: _get(_p))

    # drift is not a plain GET dump: it must flag a stale reference.
    drift = sub.add_parser("drift", help="what converge would change (+ catalog provenance)")
    drift.set_defaults(func=cmd_drift)

    ver = sub.add_parser("verify", help="re-hash models and compare to the registry")
    ver.add_argument("--backfill", action="store_true", help="record a hash for unrecorded files")
    ver.add_argument("--name", help="a single .gguf instead of all of them")
    ver.set_defaults(func=cmd_verify)

    syn = sub.add_parser("sync", help="pull the catalog from git (replaces rsync)")
    syn.set_defaults(func=cmd_sync)

    pin = sub.add_parser("pin", help="enter/exit pinned (demo) mode")
    pin.add_argument("state", choices=["on", "off"])
    pin.add_argument("--reason", required=True)
    pin.add_argument("--yes", action="store_true", help="auto-confirm the two-step")
    pin.set_defaults(func=cmd_pin)

    conv = sub.add_parser("converge", help="converge the box to desired state")
    conv.add_argument("--yes", action="store_true", help="auto-confirm destructive plans")
    conv.set_defaults(func=cmd_converge)

    start = sub.add_parser("start", help="ad-hoc start of a profile (creates drift)")
    start.add_argument("profile")
    start.set_defaults(func=cmd_start)

    stop = sub.add_parser("stop", help="stop a managed instance")
    stop.add_argument("profile")
    stop.add_argument("--yes", action="store_true", help="auto-confirm the two-step")
    stop.set_defaults(func=cmd_stop)

    _add_batch_commands(sub)
    _add_artifact_commands(sub)

    board = sub.add_parser("top", help="live terminal board of the GPU job queue")
    # Loaded here, not at import time: the TUI is an optional extra, and a build
    # without it must still run every other command.
    try:
        top: Any = importlib.import_module(f"{__package__}.tui.main")
    except ImportError:
        board.set_defaults(func=_no_tui)
    else:
        top.add_arguments(board)
        board.set_defaults(func=lambda a: top.run(a, parser.prog))

    tok = sub.add_parser("token-new", help="mint a token into a local tokens.json")
    tok.add_argument("name")
    tok.add_argument("--scopes", default="read")
    tok.add_argument("--tokens-file", default="/data/registry/tokens.json")
    tok.set_defaults(func=cmd_token_new)

    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


def _add_batch_commands(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """One-shot runs, their logs, and spike file staging."""
    run = sub.add_parser("run", help="start a one-shot service (restart: no); --wait for its exit")
    run.add_argument("service")
    run.add_argument("--wait", action="store_true", help="poll until it exits; exit with its code")
    run.add_argument("--env", action="append", default=[], metavar="K=V", help="per-run env")
    run.add_argument(
        "--timeout", type=int, default=0, metavar="S", help="stop WAITING after S s (0 = never)"
    )
    run.set_defaults(func=cmd_run)

    logs = sub.add_parser("logs", help="a container's output, via the API")
    logs.add_argument("service")
    logs.add_argument("--tail", type=int, default=200)
    logs.set_defaults(func=cmd_logs)

    put = sub.add_parser("put", help="copy a local file into /data/spikes/<spike>/<path>")
    put.add_argument("local")
    put.add_argument("dest", metavar="SPIKE/PATH")
    put.set_defaults(func=cmd_put)

    get = sub.add_parser("get", help="copy /data/spikes/<spike>/<path> to a local file")
    get.add_argument("source", metavar="SPIKE/PATH")
    get.add_argument("local")
    get.set_defaults(func=cmd_get)

    ls = sub.add_parser("ls", help="files in a spike directory")
    ls.add_argument("target", metavar="SPIKE[/SUBDIR]")
    ls.set_defaults(func=cmd_ls)


def _add_artifact_commands(sub: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    # The annotation is quoted on purpose: argparse._SubParsersAction is generic
    # to type checkers but NOT subscriptable at runtime, and an unquoted
    # annotation is evaluated at import — mypy and pytest both stayed green
    # while `gdr` died on import.
    """The model-artifact plane: browse HF, download, follow jobs, delete."""
    srch = sub.add_parser("search", help="find GGUF repos on Hugging Face")
    srch.add_argument("query")
    srch.add_argument("--limit", type=int, default=20)
    srch.set_defaults(func=cmd_search)

    files = sub.add_parser("files", help="downloadable files in a repo (sizes + sha256)")
    files.add_argument("repo")
    files.add_argument("--kind", choices=sorted(MODEL_KINDS), default=DEFAULT_KIND)
    files.set_defaults(func=cmd_files)

    dl = sub.add_parser("download", help="download a model file into the registry (background job)")
    dl.add_argument("repo")
    dl.add_argument("filename")
    dl.add_argument(
        "--kind",
        choices=sorted(MODEL_KINDS),
        default=DEFAULT_KIND,
        help="which store: gguf (llama.cpp) or diffusion (.safetensors for ComfyUI)",
    )
    dl.add_argument("--wait", action="store_true", help="poll until the job finishes")
    dl.set_defaults(func=cmd_download)

    job = sub.add_parser("job", help="one job's record")
    job.add_argument("job_id")
    job.add_argument("--wait", action="store_true", help="poll until the job finishes")
    job.set_defaults(func=cmd_job)

    cancel = sub.add_parser("cancel", help="cancel a running download")
    cancel.add_argument("job_id")
    cancel.set_defaults(func=cmd_cancel)

    rm = sub.add_parser("rm", help="delete a GGUF from the registry")
    rm.add_argument("name")
    rm.add_argument("--yes", action="store_true", help="auto-confirm the two-step")
    rm.set_defaults(func=cmd_rm)


if __name__ == "__main__":
    raise SystemExit(main())
