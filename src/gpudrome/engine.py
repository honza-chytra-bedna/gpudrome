# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The engine seam (requirements §4.3): serving instances as docker containers.

Everything the manager serves — llama.cpp profiles and curated service
containers (whisperx and relatives) — compiles down to one ``ServiceSpec``:
image + argv + port + health path + volumes + env. Containers run on host
networking with ``lm.*`` labels carrying identity: spec name, a sha over the
full spec, the serving port, and the health path. The reconciler trusts the
labels, not container guts; any spec edit changes the sha, which surfaces as
``stale`` drift.

Docker is driven via the CLI (the ``docker compose`` shell-out precedent from
the old box's wrapper); tests monkeypatch ``_run``.
"""

import dataclasses
import hashlib
import json
import subprocess
from dataclasses import dataclass

import httpx

LABEL_MANAGED = "lm.managed"
LABEL_NAME = "lm.profile"
LABEL_SHA = "lm.profile-sha"
LABEL_PORT = "lm.port"
LABEL_HEALTH = "lm.health-path"
# What the container is actually made of, as resolved at start time. The spec
# names an image by *tag*, and a tag is mutable: rebuild or re-push it and the
# spec sha is unchanged, so drift reports converged while the running container
# holds different code. Recording the resolved id closes that.
LABEL_IMAGE = "lm.image"
LABEL_IMAGE_ID = "lm.image-id"
# Whether the spec is a one-shot, and whether it holds the GPU. Both ride as
# labels because the reconciler trusts labels, never container guts: it must
# know an exited container is a FINISHED one-shot (not a crashed service), and
# the GPU preflight must name who to stop without reading specs back.
LABEL_RESTART = "lm.restart"
LABEL_GPU = "lm.gpu"

DEFAULT_RESTART = "unless-stopped"
RESTART_POLICIES = ("unless-stopped", "no", "on-failure", "always")


class EngineError(RuntimeError):
    """A docker invocation failed."""


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    """Single choke point for docker calls (monkeypatched in tests)."""
    return subprocess.run(  # noqa: S603
        argv, capture_output=True, text=True, timeout=300, check=False
    )


@dataclass(frozen=True)
class ServiceSpec:
    """A runnable serving container, engine-agnostic."""

    name: str
    image: str
    argv: tuple[str, ...] = ()
    port: int = 8080
    health_path: str | None = "/health"  # None = no HTTP health probe
    volumes: tuple[str, ...] = ()  # docker -v strings ("host:ctr[:ro]")
    env: tuple[tuple[str, str], ...] = ()  # non-secret config only
    env_file: str | None = None  # box-local secrets (HF_TOKEN etc.) — never in configs
    gpu: bool = True
    # Docker restart policy. "no" makes the service a ONE-SHOT: the container
    # exits with its own code and stays exited, instead of being restarted (and
    # the job re-run, holding the GPU each time) by docker.
    restart: str = DEFAULT_RESTART
    # What a start needs free on the GPU (GB). A preflight hint, not a runtime
    # setting: see ``sha``.
    vram_gb: float | None = None

    @property
    def one_shot(self) -> bool:
        return self.restart == "no"

    def sha(self) -> str:
        """Identity of the serving configuration.

        Fields added after the sha was first defined are left OUT while they hold
        their default (``restart``) or always (``vram_gb``, which only gates a
        start): hashing them unconditionally would change the sha of every spec
        already running, and the next drift would read ``restart`` on the whole
        box.
        """
        doc = dataclasses.asdict(self)
        del doc["vram_gb"]
        if doc["restart"] == DEFAULT_RESTART:
            del doc["restart"]
        canonical = json.dumps(doc, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclass
class Instance:
    """A managed serving container, as seen by ``docker ps``."""

    name: str
    container_id: str
    state: str  # running / exited / created / ...
    status: str  # human string ("Up 2 hours")
    spec_sha: str
    port: int | None
    health_path: str | None
    healthy: bool | None = None  # filled by the API layer, None = not probed
    image: str | None = None  # the tag this was started from
    image_id: str | None = None  # what that tag resolved to AT START
    engine_build: str | None = None  # filled by the API layer, None = not probed
    restart: str | None = None  # None = started before the label existed
    gpu: bool = True  # unknown (old container) counts as holding the GPU
    exit_code: int | None = None  # only for exited containers, filled via inspect()
    started_at: str | None = None
    finished_at: str | None = None

    @property
    def one_shot(self) -> bool:
        return self.restart == "no"


def container_name(spec_name: str) -> str:
    return f"lm-{spec_name}"


def _parse_labels(raw: str) -> dict[str, str]:
    labels = {}
    for pair in raw.split(","):
        key, sep, value = pair.partition("=")
        if sep:
            labels[key] = value
    return labels


def ps() -> list[Instance]:
    """All managed containers (running or not), by label."""
    out = _run(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            f"label={LABEL_MANAGED}=1",
            "--format",
            "{{json .}}",
        ]
    )
    if out.returncode != 0:
        raise EngineError(out.stderr.strip() or "docker ps failed")
    instances = []
    for line in out.stdout.splitlines():
        row = json.loads(line)
        labels = _parse_labels(row.get("Labels", ""))
        port_raw = labels.get(LABEL_PORT, "")
        instances.append(
            Instance(
                name=labels.get(LABEL_NAME, row["Names"]),
                container_id=row["ID"],
                state=row["State"],
                status=row["Status"],
                spec_sha=labels.get(LABEL_SHA, ""),
                port=int(port_raw) if port_raw.isdigit() else None,
                health_path=labels.get(LABEL_HEALTH) or None,
                image=labels.get(LABEL_IMAGE) or None,
                image_id=labels.get(LABEL_IMAGE_ID) or None,
                restart=labels.get(LABEL_RESTART) or None,
                gpu=labels.get(LABEL_GPU, "1") != "0",
            )
        )
    return instances


_DOCKER_ZERO_TIME = "0001-01-01T00:00:00Z"  # docker's "never"


def inspect_state(name: str) -> dict[str, int | str | None]:
    """Exit code and start/finish times of a managed container.

    ``docker ps`` only carries these inside a human string ("Exited (3) 2
    minutes ago") and has no timestamps, so a one-shot's outcome needs one
    ``inspect``. A container that is still running has no finish time.
    """
    out = _run(["docker", "inspect", container_name(name), "--format", "{{json .State}}"])
    if out.returncode != 0:
        raise EngineError(out.stderr.strip() or f"docker inspect failed for {name}")
    state = json.loads(out.stdout)
    running = bool(state.get("Running"))

    def stamp(key: str) -> str | None:
        value = state.get(key)
        return None if not value or value == _DOCKER_ZERO_TIME else str(value)

    return {
        "exit_code": None if running else int(state.get("ExitCode", 0)),
        "started_at": stamp("StartedAt"),
        "finished_at": None if running else stamp("FinishedAt"),
    }


def logs(name: str, tail: int) -> str:
    """The last *tail* lines of a managed container's output (stdout + stderr)."""
    out = _run(["docker", "logs", "--tail", str(tail), container_name(name)])
    if out.returncode != 0:
        raise EngineError(out.stderr.strip() or f"docker logs failed for {name}")
    # docker replays the container's two streams on the two of ours.
    return out.stdout + out.stderr


def remove_if_exited(name: str) -> bool:
    """Clear a FINISHED container out of the way of a fresh run of the same name.

    Only a one-shot's leftover is ever removed; a running container is left for
    the caller to refuse. Returns whether something was removed.
    """
    for inst in ps():
        if inst.name == name and inst.state != "running":
            stop(name)
            return True
    return False


def image_id(image: str) -> str | None:
    """What *image* resolves to locally right now; None if it is not present.

    The local image id, not ``RepoDigests``: an image built on the box (
    ``my-stt:latest``) has no repo digest at all, and that is precisely
    the case this exists for. The id changes whenever the content does,
    whether it was rebuilt locally or re-pulled.
    """
    out = _run(["docker", "image", "inspect", image, "--format", "{{.Id}}"])
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def engine_build(port: int | None) -> str | None:
    """The llama.cpp build actually serving on *port* (``b10088-67b9b0e7f``).

    Asked of the running process rather than read off config, because the config
    can be wrong in ways the config cannot detect: the image tag is mutable, and
    a container can be started by hand. None when the port does not answer or
    the engine has no ``/props`` (whisperx and friends) — same convention as
    ``health()`` returning None for "not probed".

    Only ``build_info`` is read here. Do not extend this to report generation
    settings from the same payload: ``/props`` snapshots
    ``default_generation_settings`` before slot init, so ``--n-predict N`` still
    reads ``-1`` there. That has already misled one reader into an incorrect
    published claim.
    """
    if port is None:
        return None
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}/props", timeout=2.0)
    except httpx.HTTPError:
        return None
    if resp.status_code != httpx.codes.OK:
        return None
    try:
        build = resp.json().get("build_info")
    except ValueError:  # not JSON — not a llama.cpp engine
        return None
    return str(build) if build else None


def start(spec: ServiceSpec, extra_env: tuple[tuple[str, str], ...] = ()) -> str:
    """Start a serving container for *spec*; returns the container id.

    *extra_env* is a per-run override (``gdr run --env``); it is appended after the
    spec's own env and the env file, where docker lets the last ``-e`` win. It is
    deliberately not part of the spec sha: it is an input to one run, not the
    definition of the service.
    """
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name(spec.name),
        "--restart",
        spec.restart,
        "--net",
        "host",
    ]
    if spec.gpu:
        cmd += ["--gpus", "all"]
    for volume in spec.volumes:
        cmd += ["-v", volume]
    for key, value in spec.env:
        cmd += ["-e", f"{key}={value}"]
    if spec.env_file:
        cmd += ["--env-file", spec.env_file]
    for key, value in extra_env:
        cmd += ["-e", f"{key}={value}"]
    # Resolve the tag now: this is the only moment the mapping tag -> content is
    # knowable for THIS container. Ask afterwards and you get whatever the tag
    # means then, which is the bug rather than the fix.
    cmd += [
        "--label",
        f"{LABEL_MANAGED}=1",
        "--label",
        f"{LABEL_NAME}={spec.name}",
        "--label",
        f"{LABEL_SHA}={spec.sha()}",
        "--label",
        f"{LABEL_PORT}={spec.port}",
        "--label",
        f"{LABEL_HEALTH}={spec.health_path or ''}",
        "--label",
        f"{LABEL_IMAGE}={spec.image}",
        "--label",
        f"{LABEL_IMAGE_ID}={image_id(spec.image) or ''}",
        "--label",
        f"{LABEL_RESTART}={spec.restart}",
        "--label",
        f"{LABEL_GPU}={int(spec.gpu)}",
        spec.image,
        *spec.argv,
    ]
    out = _run(cmd)
    if out.returncode != 0:
        raise EngineError(out.stderr.strip() or f"docker run failed for {spec.name}")
    return out.stdout.strip()


def stop(spec_name: str) -> None:
    """Remove the container (SIGKILL after docker's grace period)."""
    out = _run(["docker", "rm", "-f", container_name(spec_name)])
    if out.returncode != 0:
        raise EngineError(out.stderr.strip() or f"docker rm failed for {spec_name}")


def health(port: int | None, path: str | None = "/health") -> bool | None:
    """HTTP health probe; None when the instance declares no probe."""
    if port is None or path is None:
        return None
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}{path}", timeout=2.0)
    except httpx.HTTPError:
        return False
    return resp.status_code == httpx.codes.OK
