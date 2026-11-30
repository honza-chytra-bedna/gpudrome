# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Serving profiles: parse gpudrome-config ``*.args`` files and validate them
against the model registry (requirements §4.1).

Validation is what makes desired state honest — a profile referencing a model
that is not in ``/data/models/gguf`` is drift waiting to happen (the stale
``default.args`` found during the 2026-07-22 migration is the canonical case).
"""

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from gpudrome.engine import ServiceSpec

# Flags whose value names a model artifact the box must actually hold.
_MODEL_FLAGS = ("-m", "--model", "--mmproj")

DEFAULT_PORT = 8080  # llama-server's default when a profile pins no --port


def parse_args(text: str) -> dict[str, str | bool]:
    """Parse a one-flag-per-line ``.args`` file (bare flags become ``True``)."""
    args: dict[str, str | bool] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        args[parts[0]] = parts[1] if len(parts) > 1 else True
    return args


def model_refs(args: dict[str, str | bool]) -> list[str]:
    """Basenames of every model artifact the profile references."""
    refs = []
    for flag in _MODEL_FLAGS:
        value = args.get(flag)
        if isinstance(value, str):
            refs.append(PurePosixPath(value).name)
    return refs


def args_to_argv(args: dict[str, str | bool]) -> list[str]:
    """Flatten a parsed profile back to argv (file order is preserved)."""
    argv: list[str] = []
    for flag, value in args.items():
        argv.append(flag)
        if isinstance(value, str):
            argv.append(value)
    return argv


def serving_port(args: dict[str, str | bool]) -> int:
    value = args.get("--port")
    return int(value) if isinstance(value, str) else DEFAULT_PORT


@dataclass
class ProfileInfo:
    name: str
    args: dict[str, str | bool]
    model_refs: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_spec(self, models_dir: str, image: str, bind_host: str | None = None) -> ServiceSpec:
        """Compile the llama profile down to the engine's generic spec.

        *bind_host* is added as ``--host`` only where the profile names none; with
        ``None`` the argv is the profile's own, byte for byte.
        """
        argv = args_to_argv(self.args)
        if bind_host and "--host" not in self.args:
            argv += ["--host", bind_host]
        return ServiceSpec(
            name=self.name,
            image=image,
            argv=tuple(argv),
            port=serving_port(self.args),
            health_path="/health",
            volumes=(f"{models_dir}:/models:ro",),
        )


def load_profiles(
    profiles_dir: Path,
    models_dir: Path,
    suspect: dict[str, str] | None = None,
) -> list[ProfileInfo]:
    """Desired-state profiles, each validated against the model registry.

    *suspect* maps a model filename to why it is not what the registry says
    (``registry.mismatches``). Presence-by-name was the only check, so a file
    swapped under the same name validated clean and served different weights.
    A model with no record is NOT suspect: everything predating the verified
    download path would otherwise block converge on day one, which would make
    the check something people switch off.
    """
    if not profiles_dir.is_dir():
        return []
    available = {p.name for p in models_dir.glob("*.gguf")} if models_dir.is_dir() else set()
    suspect = suspect or {}
    out = []
    for path in sorted(profiles_dir.glob("*.args")):
        args = parse_args(path.read_text())
        refs = model_refs(args)
        issues = [f"model not in registry: {ref}" for ref in refs if ref not in available]
        issues += [f"{ref}: {suspect[ref]}" for ref in refs if ref in suspect]
        if not refs and "--models-dir" not in args:
            issues.append("no model pinned and no --models-dir")
        out.append(ProfileInfo(name=path.stem, args=args, model_refs=refs, issues=issues))
    return out
