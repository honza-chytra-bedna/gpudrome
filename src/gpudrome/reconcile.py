# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Declarative desired state + reconcile (requirements §4.3).

Desired state lives in gpudrome-config (``ml-server/desired-state.yaml``) — the
box never holds master config. Entries name items from one unified **catalog**:
llama profiles (``profiles/*.args``) and curated service containers
(``services/*.yaml``, whisperx and relatives) both compile to the engine's
``ServiceSpec``. ``plan()`` computes drift between the file and the containers
actually running; ``apply()`` converges. This kills a whole
drift class: what serves is what the repo says,
and any hand-started or stale instance shows up as drift.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gpudrome import engine
from gpudrome.profiles import ProfileInfo
from gpudrome.services import ServiceInfo


class CatalogMissingError(RuntimeError):
    """The catalog is not there to compare against, which is not "serve nothing"."""


_CATALOG_HINT = "check the catalogue path (GPUDROME_CONFIGS_DIR) and the checkout"


def load_desired(path: Path) -> list[str]:
    """Catalog names that should be serving (``enabled: false`` entries skip).

    Raises ``CatalogMissingError`` unless the file states a list. Reading an absent
    or truncated file as an empty list makes the plan "stop everything that is
    serving": a catalogue path that pointed at nothing did exactly that (§4.1).
    ``instances: []`` is how to ask for it on purpose.
    """
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CatalogMissingError(f"no desired state at {path}; {_CATALOG_HINT}") from None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise CatalogMissingError(
            f"cannot read {path} ({type(exc).__name__}); {_CATALOG_HINT}"
        ) from None
    entries = doc.get("instances") if isinstance(doc, dict) else None
    if not isinstance(entries, list):
        raise CatalogMissingError(f"{path} has no `instances` list; {_CATALOG_HINT}")
    names = []
    for entry in entries:
        if entry.get("enabled", True):
            names.append(str(entry["profile"]))
    return names


def require_entries(desired: list[str], cat: dict[str, "Entry"], configs_dir: Path) -> None:
    """Refuse a desired state whose profiles and services are all gone.

    Every name would be ``blocked`` and every running container would land in
    ``stop``: the same missing catalog, with one file left behind (§4.1).
    """
    if desired and not cat:
        raise CatalogMissingError(
            f"instances are desired but there are no profiles or services under"
            f" {configs_dir}; {_CATALOG_HINT}"
        )


def load_engine_image(path: Path) -> str | None:
    """The engine image declared in desired state, if any.

    The serving engine was the one thing the box ran that desired state did not
    describe: it was a default in ``settings.py``, so which llama.cpp build
    served was whatever ``docker pull`` last resolved — not a reviewable
    decision. Declaring it here restores the invariant the rest of the system
    already holds: the repo is master, the box executes.

    ``engine: {image: ...}``; absent means the settings default still applies,
    so a box with no declaration behaves exactly as before.
    """
    if not path.is_file():
        return None
    doc = yaml.safe_load(path.read_text()) or {}
    image = (doc.get("engine") or {}).get("image")
    return str(image) if image else None


def floating_tag_warning(image: str) -> str | None:
    """Flag an engine image that names no specific build.

    ``:server-cuda`` is a moving target: it meant b10088 on 2026-07-22 and
    b10331 three weeks later, and nothing on the box noticed. A declaration
    that does not name a build reintroduces exactly the problem the declaration
    exists to solve, so it is said out loud rather than accepted silently.
    """
    tag = image.rpartition(":")[2]
    if re.search(r"-b\d+$", tag):
        return None
    return (
        f"engine image {image!r} names no specific build — a moving tag can "
        "change what serves with no drift and no audit trail"
    )


@dataclass
class Entry:
    """One startable item in the unified catalog."""

    name: str
    kind: str  # "profile" | "service"
    spec: engine.ServiceSpec | None
    issues: list[str]


def catalog(
    profiles: list[ProfileInfo],
    services: list[ServiceInfo],
    models_dir: str,
    llama_image: str,
    engine_bind_host: str | None = None,
) -> dict[str, Entry]:
    """Merge profiles + services into one name -> Entry map."""
    out: dict[str, Entry] = {}
    for prof in profiles:
        spec = prof.to_spec(models_dir, llama_image, engine_bind_host) if not prof.issues else None
        out[prof.name] = Entry(name=prof.name, kind="profile", spec=spec, issues=prof.issues)
    for svc in services:
        if svc.name in out:
            out[svc.name] = Entry(
                name=svc.name,
                kind="service",
                spec=None,
                issues=[*svc.issues, "name collides with a profile"],
            )
            continue
        out[svc.name] = Entry(name=svc.name, kind="service", spec=svc.spec, issues=svc.issues)
    return out


def _image_moved(
    inst: engine.Instance,
    spec: engine.ServiceSpec,
    image_ids: dict[str, str] | None,
) -> bool:
    """Has the image behind this container's tag changed since it started?

    Only answerable when we know both ends. An instance started before this
    label existed carries no recorded id, and "unknown" must not read as
    "changed" — that would restart every pre-upgrade container once, which is
    a surprising thing for a read-only drift call to imply.
    """
    if not image_ids or inst.image_id is None:
        return False
    current = image_ids.get(spec.image)
    return current is not None and current != inst.image_id


@dataclass
class Plan:
    """Drift between desired state and running containers."""

    start: list[str] = field(default_factory=list)
    stop: list[str] = field(default_factory=list)
    restart: list[str] = field(default_factory=list)  # stale: spec sha changed
    blocked: list[dict[str, str]] = field(default_factory=list)  # desired but unstartable

    @property
    def destructive(self) -> bool:
        """True when applying would kill a running instance."""
        return bool(self.stop or self.restart)

    @property
    def empty(self) -> bool:
        return not (self.start or self.stop or self.restart)

    def signature(self) -> str:
        """Stable digest binding a confirm token to THIS plan (TOCTOU guard)."""
        canonical = json.dumps(
            {"start": self.start, "stop": self.stop, "restart": self.restart}, sort_keys=True
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "stop": self.stop,
            "restart": self.restart,
            "blocked": self.blocked,
            "destructive": self.destructive,
            "empty": self.empty,
            "signature": self.signature(),
        }


def plan(
    desired: list[str],
    cat: dict[str, Entry],
    running: list[engine.Instance],
    image_ids: dict[str, str] | None = None,
) -> Plan:
    """Compute the converge plan. Pure — no docker calls.

    *image_ids* maps an image tag to what it resolves to **now**; the caller
    supplies it (``engine.image_id``) so this stays pure and testable. Given it,
    a container whose recorded image id no longer matches its tag is stale and
    gets restarted — which is the same-tag rebuild case that the spec sha
    cannot see, because the spec names a mutable tag and the tag has not changed.

    Omit it and behaviour is exactly as before: image content is not considered.
    """
    out = Plan()

    # Validate the desired set first: unknown/broken entries and port clashes
    # never make it into start actions.
    ports_seen: dict[int, str] = {}
    startable: list[str] = []
    for name in desired:
        entry = cat.get(name)
        if entry is None:
            out.blocked.append({"profile": name, "reason": "unknown profile/service"})
            continue
        if entry.issues or entry.spec is None:
            out.blocked.append({"profile": name, "reason": "; ".join(entry.issues) or "no spec"})
            continue
        port = entry.spec.port
        if port in ports_seen:
            out.blocked.append(
                {"profile": name, "reason": f"port {port} already desired by {ports_seen[port]}"}
            )
            continue
        ports_seen[port] = name
        startable.append(name)

    by_name = {inst.name: inst for inst in running}
    for name in startable:
        entry = cat[name]
        assert entry.spec is not None  # noqa: S101 — filtered above, mypy needs help
        inst = by_name.get(name)
        if inst is None:
            out.start.append(name)
        elif (
            # A one-shot that has exited has FINISHED, it has not died: restarting
            # it would run the job again every converge.
            (inst.state != "running" and not inst.one_shot)
            or inst.spec_sha != entry.spec.sha()
            or _image_moved(inst, entry.spec, image_ids)
        ):
            out.restart.append(name)

    desired_set = set(startable)
    # An exited one-shot that nobody desires is a run's leftover, not drift: it
    # holds nothing, and `gdr ps` is where its outcome is read.
    out.stop.extend(
        sorted(
            inst.name
            for inst in running
            if inst.name not in desired_set and not (inst.one_shot and inst.state != "running")
        )
    )
    return out


def apply(the_plan: Plan, cat: dict[str, Entry]) -> list[dict[str, str]]:
    """Execute the plan; one report row per action, failures don't abort the rest."""
    report = []

    def attempt(action: str, name: str) -> None:
        try:
            if action in ("stop", "restart"):
                engine.stop(name)
            if action in ("start", "restart"):
                spec = cat[name].spec
                if spec is None:  # pragma: no cover — plan() filters these
                    raise engine.EngineError(f"no spec for {name}")
                engine.start(spec)
        except engine.EngineError as exc:
            report.append({"action": action, "profile": name, "outcome": f"error: {exc}"})
        else:
            report.append({"action": action, "profile": name, "outcome": "ok"})

    # Stops first: frees VRAM and ports before anything new starts.
    for name in the_plan.stop:
        attempt("stop", name)
    for name in the_plan.restart:
        attempt("restart", name)
    for name in the_plan.start:
        attempt("start", name)
    return report
