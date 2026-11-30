# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Runtime settings. Everything box-specific is config, never code.

All persistent state derives from ``data_root`` (the NVMe, requirements §4.7);
tests point ``data_root`` at a tmp dir and get a fully isolated manager.
"""

import importlib
from pathlib import Path
from typing import Any

from pydantic import field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# What a download may fetch, per kind: the file suffixes each kind accepts. Each
# kind lands flat in its own ``models/<kind>/`` with its own provenance file, so
# nothing that reads the GGUF store (profiles, ``/api/models``, verify) ever sees
# another kind's files.
#
# ``diffusion`` is the render plane's weights (ComfyUI: diffusion models, text
# encoders, VAEs, audio encoders). It is ``.safetensors`` ONLY, on purpose:
# ``.pth``/``.ckpt``/``.bin`` are pickles, and loading a pickle executes code, so
# a typo in a repo name would be a code-execution path onto the GPU box.
MODEL_KINDS: dict[str, tuple[str, ...]] = {
    "gguf": (".gguf",),
    "diffusion": (".safetensors",),
}
DEFAULT_KIND = "gguf"

# An optional module an installation may add next to this one to carry its own
# defaults. A fresh install has none and runs on the safe values below.
_DEPLOYMENT_MODULE = f"{__package__}.deployment"


def deployment_defaults() -> dict[str, Any]:
    """The installation's overrides of the code defaults; empty without the module.

    An unknown key is an error: a misspelt one would silently leave the default
    in force, which for a bind address is a deploy that stops answering.
    """
    try:
        module = importlib.import_module(_DEPLOYMENT_MODULE)
    except ModuleNotFoundError as exc:
        # Only the module itself being absent; a broken import inside it must show.
        if exc.name != _DEPLOYMENT_MODULE:
            raise
        return {}
    defaults: dict[str, Any] = dict(module.DEFAULTS)
    unknown = set(defaults) - set(Settings.model_fields)
    if unknown:
        raise ValueError(f"unknown deployment default(s): {', '.join(sorted(unknown))}")
    return defaults


class Settings(BaseSettings):
    """Environment-driven settings (prefix ``GPUDROME_``)."""

    model_config = SettingsConfigDict(env_prefix="gpudrome_")

    # Where the API and the request-lane proxy listen. Loopback unless told
    # otherwise: nothing here speaks TLS, so a wider bind belongs behind a front
    # that does (see SECURITY.md).
    host: str = "127.0.0.1"
    port: int = 8100
    # Whether the request lane refuses inference without a token it knows (one in
    # the dispatch config's map, or one in tokens.json with the ``jobs`` scope).
    proxy_require_token: bool = True
    # ``--host`` given to llama.cpp profiles that name none. The stock server
    # image listens on every interface and containers use host networking, so
    # without it the engine port answers around the proxy and its token. Empty =
    # leave profiles' argv alone.
    engine_bind_host: str | None = "127.0.0.1"
    # Where the CLI connects when no URL variable is set.
    cli_url: str = "http://127.0.0.1:8100"
    # The NVMe artifact root; the manager refuses to start without its skeleton
    # (see bootstrap/bootstrap.sh and docs/requirements.md §4.7).
    data_root: Path = Path("/data")
    # The checkout of the catalog repository: profiles, services and desired
    # state, under its ``ml-server/``. Unset or empty = ``configs_dir`` follows
    # ``data_root`` (see ``_default_configs_dir``). A path with nothing in it
    # makes drift and converge refuse (reconcile.CatalogMissingError).
    configs_dir: Path = Path()
    # Serving engine image (the engine seam, v1 = llama.cpp). Swapping the
    # engine is config, never code.
    llama_image: str = "ghcr.io/ggml-org/llama.cpp:server-cuda"
    # A download must fit with room to spare: /data hitting 89% is the incident
    # behind §4.7's GC policy, and "it fitted exactly" is how you get there.
    disk_headroom: float = 1.2
    # Largest single file `gdr put` / `gdr get` will move. Model weights have their
    # own plane (downloads); this is for spike inputs and outputs.
    spike_max_file_bytes: int = 4 * 1024**3

    @field_validator("engine_bind_host")
    @classmethod
    def _empty_is_none(cls, value: str | None) -> str | None:
        return value or None

    @model_validator(mode="after")
    def _default_configs_dir(self) -> "Settings":
        # ``Path("")`` is ``Path()``, so an empty variable does not mean "the
        # directory the service happened to start in".
        if self.configs_dir == Path():
            self.configs_dir = self.registry_dir / "gpudrome-config"
        else:
            self.configs_dir = self.configs_dir.expanduser()
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Last = lowest priority: arguments and environment still win.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            InitSettingsSource(settings_cls, init_kwargs=deployment_defaults()),
        )

    @property
    def registry_dir(self) -> Path:
        return self.data_root / "registry"

    @property
    def tokens_file(self) -> Path:
        """Hashed bearer tokens (never plaintext) — see gpudrome.auth."""
        return self.registry_dir / "tokens.json"

    @property
    def audit_db(self) -> Path:
        """Append-only audit ledger (sqlite, immutability triggers)."""
        return self.registry_dir / "audit.db"

    @property
    def pinned_file(self) -> Path:
        """Pinned/demo-mode state (requirements §4.2)."""
        return self.registry_dir / "pinned.json"

    @property
    def confirm_secret_file(self) -> Path:
        """HMAC secret backing the confirm two-step for disruptive ops."""
        return self.registry_dir / "confirm.secret"

    @property
    def models_dir(self) -> Path:
        return self.data_root / "models" / "gguf"

    def kind_dir(self, kind: str) -> Path:
        """Where a verified download of *kind* is promoted (``models/<kind>/``).

        ``gguf`` resolves to exactly ``models_dir``, so the GGUF path is
        unchanged by the existence of other kinds.
        """
        if kind not in MODEL_KINDS:
            raise ValueError(f"unknown model kind: {kind!r}")
        return self.data_root / "models" / kind

    def kind_registry_file(self, kind: str) -> Path:
        """Provenance for *kind*: ``models.json`` for gguf (unchanged), else
        ``models-<kind>.json``. Kept apart because the GGUF registry is keyed by
        bare filename and verified against ``models/gguf/``, where a foreign
        entry would read as a missing model."""
        if kind not in MODEL_KINDS:
            raise ValueError(f"unknown model kind: {kind!r}")
        if kind == DEFAULT_KIND:
            return self.models_registry_file
        return self.registry_dir / f"models-{kind}.json"

    @property
    def staging_dir(self) -> Path:
        """In-flight downloads (§4.7), shared by every kind. Nothing here is ever
        served: a file is promoted into its ``kind_dir`` only after its sha256
        verifies."""
        return self.data_root / "models" / "staging"

    @property
    def spikes_dir(self) -> Path:
        """Per-spike working trees (``spikes/<spike>/``) — the only place
        ``gdr put``/``get``/``ls`` can reach. Mounted into batch containers."""
        return self.data_root / "spikes"

    @property
    def jobs_dir(self) -> Path:
        return self.data_root / "jobs"

    @property
    def models_registry_file(self) -> Path:
        """Provenance for every served artifact: what each .gguf actually IS.

        Under registry/ rather than models/ because it describes the store
        rather than being part of it — engines mount models/ read-only.
        """
        return self.registry_dir / "models.json"

    @property
    def hf_token_file(self) -> Path:
        """Box-local Hugging Face token (0600), never in git — and separate from
        whisperx's pyannote token so either can be rotated on its own. Only
        gated repos need it."""
        return self.registry_dir / "hf.token"

    @property
    def dispatch_config_file(self) -> Path:
        """Request-lane classes, priorities and token map (box-local; optional)."""
        return self.registry_dir / "dispatch.json"

    @property
    def dispatch_db(self) -> Path:
        """Append-only dispatch ledger: one row per admission."""
        return self.registry_dir / "dispatch.db"

    @property
    def job_types_file(self) -> Path:
        """Job-lane job types (box-local; no file, nothing can be submitted)."""
        return self.registry_dir / "jobtypes.json"

    @property
    def joblane_db(self) -> Path:
        """Job-lane state and its append-only ledger."""
        return self.registry_dir / "joblane.db"

    @property
    def dispatch_hold_file(self) -> Path:
        """Who the request lane may admit: written by the job lane, read by the proxy."""
        return self.registry_dir / "dispatch-hold.json"

    @property
    def dispatch_ack_file(self) -> Path:
        """What the proxy has applied and sees: written by it, read by the job lane."""
        return self.registry_dir / "dispatch-ack.json"

    @property
    def profiles_dir(self) -> Path:
        return self.configs_dir / "ml-server" / "profiles"

    @property
    def services_dir(self) -> Path:
        """Curated service containers (whisperx and relatives) — see services.py."""
        return self.configs_dir / "ml-server" / "services"

    @property
    def desired_state_file(self) -> Path:
        """What should be serving — reconciled by ``gpudrome.reconcile``."""
        return self.configs_dir / "ml-server" / "desired-state.yaml"
