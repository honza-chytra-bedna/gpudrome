# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""``gdr`` argument wiring.

This file exists because of a bug that shipped through a green ``make check``:
``_add_artifact_commands`` was annotated ``argparse._SubParsersAction[...]``,
which type checkers accept and Python evaluates at import — so mypy passed,
pytest passed, and ``gdr`` died with ``TypeError: not subscriptable`` on the
first real invocation. Nothing in the suite imported the CLI. Now something does.
"""

import argparse
from typing import Any

import pytest

from gpudrome import cli


def test_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ("search", "files", "download", "jobs", "job", "cancel", "staging", "rm"):
        assert command in out


def test_read_commands_hit_the_right_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def _record(path: str) -> int:
        seen.append(path)
        return 0

    monkeypatch.setattr(cli, "_get", _record)
    assert cli.main(["search", "qwen3", "--limit", "5"]) == 0
    assert cli.main(["files", "unsloth/Demo-GGUF"]) == 0
    assert cli.main(["files", "Comfy-Org/Wan_2.2", "--kind", "diffusion"]) == 0
    assert cli.main(["job", "20260809T120000-ab12"]) == 0
    assert cli.main(["staging"]) == 0
    assert seen == [
        "/api/models/search?q=qwen3&limit=5",
        "/api/models/files?repo=unsloth/Demo-GGUF",
        "/api/models/files?repo=Comfy-Org/Wan_2.2&kind=diffusion",
        "/api/jobs/20260809T120000-ab12",
        "/api/models/staging",
    ]


class _Resp:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._payload, self.status_code = payload, status

    def json(self) -> dict[str, Any]:
        return self._payload

    @property
    def is_success(self) -> bool:
        return self.status_code < 400


class _FakeClient:
    def __init__(self, calls: list[tuple[str, str, Any]], payload: dict[str, Any]) -> None:
        self.calls, self.payload = calls, payload
        self.headers_seen: Any = None

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def post(self, path: str, json: Any = None, headers: Any = None) -> _Resp:
        self.calls.append(("POST", path, json))
        self.headers_seen = headers
        return _Resp(self.payload)

    def request(self, method: str, path: str, json: Any = None, headers: Any = None) -> _Resp:
        self.calls.append((method, path, json))
        self.headers_seen = headers
        return _Resp(self.payload)

    def get(self, path: str) -> _Resp:
        self.calls.append(("GET", path, None))
        return _Resp(self.payload)


def test_download_submits_repo_and_filename(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, Any]] = []
    payload = {"id": "job-1", "state": "done"}
    monkeypatch.setattr(cli, "_client", lambda: _FakeClient(calls, payload))
    assert cli.main(["download", "unsloth/Demo-GGUF", "demo-Q8_0.gguf"]) == 0
    body = {"repo": "unsloth/Demo-GGUF", "filename": "demo-Q8_0.gguf", "kind": "gguf"}
    assert calls == [("POST", "/api/models/download", body)]


def test_download_passes_the_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, Any]] = []
    payload = {"id": "job-1", "state": "done"}
    monkeypatch.setattr(cli, "_client", lambda: _FakeClient(calls, payload))
    argv = ["download", "Comfy-Org/Wan_2.2", "vae/wan2.2_vae.safetensors", "--kind", "diffusion"]
    assert cli.main(argv) == 0
    assert calls[0][2]["kind"] == "diffusion"
    with pytest.raises(SystemExit):
        cli.main(["download", "r", "f.pth", "--kind", "pickles"])


def test_rm_uses_delete_not_post(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, Any]] = []
    monkeypatch.setattr(cli, "_client", lambda: _FakeClient(calls, {"deleted": "x.gguf"}))
    assert cli.main(["rm", "x.gguf", "--yes"]) == 0
    assert calls[0][0] == "DELETE"
    assert calls[0][1] == "/api/models/x.gguf"


def test_cancel_posts_to_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, Any]] = []
    monkeypatch.setattr(cli, "_client", lambda: _FakeClient(calls, {"state": "cancelled"}))
    assert cli.main(["cancel", "job-1"]) == 0
    assert calls == [("POST", "/api/jobs/job-1/cancel", None)]


def test_subparser_helper_runs_at_runtime() -> None:
    """The exact failure: a runtime-hostile annotation on this helper."""
    parser = argparse.ArgumentParser()
    cli._add_artifact_commands(parser.add_subparsers(dest="cmd"))
    assert parser.parse_args(["download", "r", "f.gguf"]).filename == "f.gguf"
