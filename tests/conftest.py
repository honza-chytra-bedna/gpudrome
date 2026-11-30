# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: an isolated manager over a tmp /data with minted tokens,
plus a stateful fake docker for the engine seam."""

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gpudrome import engine
from gpudrome.app import DATA_SKELETON, create_app
from gpudrome.auth import hash_token
from gpudrome.settings import Settings

READ_TOKEN = "test-read-token"  # noqa: S105 — test fixture, not a credential
OPERATE_TOKEN = "test-operate-token"  # noqa: S105
ADMIN_TOKEN = "test-admin-token"  # noqa: S105


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    for d in DATA_SKELETON:
        (tmp_path / d).mkdir(parents=True)
    tokens = [
        {"name": "reader", "token_sha256": hash_token(READ_TOKEN), "scopes": ["read"]},
        {"name": "operator", "token_sha256": hash_token(OPERATE_TOKEN), "scopes": ["operate"]},
        # admin holds ONLY the admin scope: the hierarchy tests prove implication.
        {"name": "root", "token_sha256": hash_token(ADMIN_TOKEN), "scopes": ["admin"]},
    ]
    (tmp_path / "registry" / "tokens.json").write_text(json.dumps(tokens))
    return tmp_path


@pytest.fixture
def settings(data_root: Path) -> Settings:
    return Settings(data_root=data_root)


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class FakeDocker:
    """Stateful stand-in for the docker CLI behind ``engine._run``."""

    def __init__(self) -> None:
        self.containers: dict[str, dict[str, object]] = {}
        self.calls: list[list[str]] = []
        # image tag -> the content it currently resolves to. Rebuilding an image
        # under the same tag is just reassigning here, which is exactly the
        # move a spec sha is blind to. Unknown tags resolve to a stable default so
        # existing tests need no changes.
        self.images: dict[str, str] = {}
        # container name -> what `docker logs` prints
        self.logs: dict[str, str] = {}

    def finish(self, name: str, code: int = 0) -> None:
        """The container's process exits with *code* (a one-shot finishing)."""
        self.containers[name].update(state="exited", exit_code=code)

    def image_id_of(self, image: str) -> str:
        return self.images.setdefault(image, f"sha256:{abs(hash(image)) % 10**12:012d}")

    def rebuild(self, image: str) -> str:
        """Re-tag *image* to new content, as `docker build -t <same tag>` does."""
        new = f"sha256:rebuilt{len(self.images):04d}{abs(hash(image)) % 10**6:06d}"
        self.images[image] = new
        return new

    def _done(
        self, argv: list[str], code: int = 0, out: str = "", err: str = ""
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=argv, returncode=code, stdout=out, stderr=err)

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:  # noqa: PLR0911 — one branch per docker verb
        self.calls.append(argv)
        cmd = argv[1]
        if cmd == "ps":
            lines = []
            for name, c in self.containers.items():
                labels = c["labels"]
                assert isinstance(labels, dict)
                lines.append(
                    json.dumps(
                        {
                            "ID": c["id"],
                            "Names": name,
                            "State": c["state"],
                            "Status": "Up 5 seconds"
                            if c["state"] == "running"
                            else f"Exited ({c.get('exit_code', 0)}) 3 seconds ago",
                            "Labels": ",".join(f"{k}={v}" for k, v in labels.items()),
                        }
                    )
                )
            return self._done(argv, out="\n".join(lines))
        if cmd == "run":
            name = argv[argv.index("--name") + 1]
            run_labels: dict[str, str] = {}
            for i, arg in enumerate(argv):
                if arg == "--label":
                    key, _, value = argv[i + 1].partition("=")
                    run_labels[key] = value
            cid = f"fake{len(self.containers):04d}"
            self.containers[name] = {
                "id": cid,
                "state": "running",
                "labels": run_labels,
                "restart": argv[argv.index("--restart") + 1],
            }
            return self._done(argv, out=f"{cid}\n")
        if cmd == "rm":
            name = argv[-1]
            if name not in self.containers:
                return self._done(argv, code=1, err=f"No such container: {name}")
            del self.containers[name]
            return self._done(argv, out=f"{name}\n")
        if cmd == "inspect":
            box = self.containers.get(argv[2])
            if box is None:
                return self._done(argv, code=1, err=f"No such object: {argv[2]}")
            running = box["state"] == "running"
            state = {
                "Running": running,
                "ExitCode": 0 if running else box.get("exit_code", 0),
                "StartedAt": "2026-10-05T11:00:00.5Z",
                "FinishedAt": "0001-01-01T00:00:00Z" if running else "2026-10-05T11:04:00.5Z",
            }
            return self._done(argv, out=json.dumps(state))
        if cmd == "logs":
            if argv[-1] not in self.containers:
                return self._done(argv, code=1, err=f"No such container: {argv[-1]}")
            lines = self.logs.get(argv[-1], "").splitlines()
            return self._done(argv, out="".join(f"{x}\n" for x in lines[-int(argv[3]) :]))
        if cmd == "image" and argv[2] == "inspect":
            return self._done(argv, out=f"{self.image_id_of(argv[3])}\n")
        return self._done(argv, code=1, err=f"fake docker: unhandled {cmd}")


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    fake = FakeDocker()
    monkeypatch.setattr(engine, "_run", fake)
    # Instances on the fake docker have no real port to probe.
    monkeypatch.setattr(engine, "health", lambda port, path="/health": bool(port and path))
    return fake


@pytest.fixture
def serving_setup(settings: Settings) -> Settings:
    """Profiles + a model + desired state in the tmp registry: ``alpha`` is
    desired and startable, ``beta`` startable but undesired, ``broken`` stale."""
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / "model-a.gguf").touch()
    settings.profiles_dir.mkdir(parents=True, exist_ok=True)
    (settings.profiles_dir / "alpha.args").write_text("-m /models/model-a.gguf\n--port 8080\n")
    (settings.profiles_dir / "beta.args").write_text("-m /models/model-a.gguf\n--port 8081\n")
    (settings.profiles_dir / "broken.args").write_text("-m /models/missing.gguf\n")
    settings.services_dir.mkdir(parents=True, exist_ok=True)
    (settings.services_dir / "stt.yaml").write_text(
        "image: example/stt:latest\nport: 9200\nenv:\n  MODEL: large-v3\n"
    )
    (settings.services_dir / "badsvc.yaml").write_text("port: notaport\n")
    settings.desired_state_file.write_text("instances:\n  - profile: alpha\n")
    return settings
