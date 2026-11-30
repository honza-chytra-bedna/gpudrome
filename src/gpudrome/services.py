# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Curated service containers (whisperx and relatives) from gpudrome-config
``ml-server/services/*.yaml``.

This is NOT arbitrary-container ML (a locked non-goal): every service is a
reviewed YAML in the fleet-config repo, and only the day-one workload classes
belong there. Secrets never ride in the YAML — ``env`` is for plain config,
``env_file`` points at a box-local file (e.g. ``/data/services/whisperx/env``
holding ``HF_TOKEN``).
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from gpudrome.engine import DEFAULT_RESTART, RESTART_POLICIES, ServiceSpec

_KNOWN_KEYS = {
    "image",
    "argv",
    "port",
    "health_path",
    "volumes",
    "env",
    "env_file",
    "gpu",
    "restart",
    "vram_gb",
}


@dataclass
class ServiceInfo:
    name: str
    spec: ServiceSpec | None  # None when the YAML is invalid
    issues: list[str]


def _parse(name: str, doc: object) -> ServiceInfo:
    issues: list[str] = []
    if not isinstance(doc, dict):
        return ServiceInfo(name=name, spec=None, issues=["not a mapping"])
    issues.extend(f"unknown key: {k}" for k in sorted(set(doc) - _KNOWN_KEYS))
    image = doc.get("image")
    if not isinstance(image, str) or not image:
        issues.append("missing/invalid 'image'")
    port = doc.get("port")
    if not isinstance(port, int) or isinstance(port, bool):
        issues.append("missing/invalid 'port'")
    env = doc.get("env", {})
    if not isinstance(env, dict):
        issues.append("'env' must be a mapping")
        env = {}
    restart = doc.get("restart", DEFAULT_RESTART)
    if restart is False:
        # YAML 1.1 reads an unquoted `restart: no` as the boolean False.
        restart = "no"
    if restart not in RESTART_POLICIES:
        issues.append(f"'restart' must be one of {', '.join(RESTART_POLICIES)}")
    vram = doc.get("vram_gb")
    if vram is not None and (
        isinstance(vram, bool) or not isinstance(vram, int | float) or vram <= 0
    ):
        issues.append("'vram_gb' must be a positive number")
    if issues:
        return ServiceInfo(name=name, spec=None, issues=issues)
    assert isinstance(image, str)  # noqa: S101 — narrowed above, mypy needs help
    assert isinstance(port, int)  # noqa: S101
    health_path = doc.get("health_path", "/health")
    env_file = doc.get("env_file")
    spec = ServiceSpec(
        name=name,
        image=image,
        argv=tuple(str(a) for a in doc.get("argv", [])),
        port=port,
        health_path=str(health_path) if health_path is not None else None,
        volumes=tuple(str(v) for v in doc.get("volumes", [])),
        env=tuple(sorted((str(k), str(v)) for k, v in env.items())),
        env_file=str(env_file) if env_file is not None else None,
        gpu=bool(doc.get("gpu", True)),
        restart=str(restart),
        vram_gb=float(vram) if vram is not None else None,
    )
    return ServiceInfo(name=name, spec=spec, issues=[])


def load_services(services_dir: Path) -> list[ServiceInfo]:
    """Every curated service, each validated to a ServiceSpec (or issues)."""
    if not services_dir.is_dir():
        return []
    out = []
    for path in sorted(services_dir.glob("*.yaml")):
        try:
            doc = yaml.safe_load(path.read_text())
        except yaml.YAMLError as exc:
            out.append(ServiceInfo(name=path.stem, spec=None, issues=[f"invalid yaml: {exc}"]))
            continue
        out.append(_parse(path.stem, doc))
    return out
