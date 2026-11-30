# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""FastAPI application.

v1 core surface: /healthz (open) + /api (token-scoped: status, telemetry,
models, profiles, audit, pinned mode). Serving lifecycle, reconciler, and the
job scheduler land behind the engine seam per docs/requirements.md §6.
"""

import subprocess
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from gpudrome import __version__
from gpudrome.api import router
from gpudrome.joblane.api import router as gpu_router
from gpudrome.joblane.service import JobLane
from gpudrome.jobs import JobStore
from gpudrome.settings import Settings

# §4.7 skeleton — the manager refuses to run without it (bootstrap creates it).
DATA_SKELETON = (
    "models/gguf",
    "models/staging",
    "checkpoints",
    "datasets",
    "registry",
    "services",
    "jobs",
    "scratch",
)


def _git_rev() -> str:
    """Best-effort build identity (the zombie-server lesson: identify the code, not the port)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=2,
            cwd=Path(__file__).parent,
            check=False,
        )
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def data_layout_ok(root: Path) -> bool:
    """True iff the §4.7 skeleton exists under *root*."""
    return all((root / d).is_dir() for d in DATA_SKELETON)


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="gpudrome", version=__version__)
    app.state.settings = settings or Settings()
    # One store per process. Its run id is what lets a job left mid-flight by a
    # previous process report ``interrupted`` instead of a ``running`` that will
    # never advance.
    app.state.jobs = JobStore(app.state.settings.jobs_dir)
    # GPU job lane (§4.9). Touches no disk until its first call.
    app.state.joblane = JobLane(app.state.settings)
    # Captured once at startup: healthz must report the code THIS process runs,
    # not whatever the checkout has drifted to since (the zombie-server lesson).
    rev = _git_rev()

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        st: Settings = app.state.settings
        return {
            "status": "ok",
            "service": "gpudrome",
            "version": __version__,
            "rev": rev,
            "root": str(Path(__file__).resolve().parents[2]),
            "data_root": str(st.data_root),
            "data_layout_ok": data_layout_ok(st.data_root),
        }

    app.include_router(router)
    app.include_router(gpu_router)
    return app


app = create_app()
