# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Unit coverage: audit immutability, profile parsing/validation, telemetry shape."""

import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from gpudrome import audit, registry, telemetry
from gpudrome.profiles import load_profiles, model_refs, parse_args


def test_audit_is_append_only(tmp_path: Path) -> None:
    db = tmp_path / "audit.db"
    audit.record(db, "tester", "thing", {"a": 1}, "ok")
    assert audit.tail(db)[0]["action"] == "thing"
    with sqlite3.connect(db) as conn:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE audit SET outcome = 'tampered'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM audit")


def test_parse_args_flags_and_values() -> None:
    args = parse_args("# comment\n-m /models/foo.gguf\n--flash-attn on\n--jinja\n\n")
    assert args == {"-m": "/models/foo.gguf", "--flash-attn": "on", "--jinja": True}
    assert model_refs(args) == ["foo.gguf"]


def test_profile_validation_catches_stale_model(tmp_path: Path) -> None:
    profiles_dir = tmp_path / "profiles"
    models_dir = tmp_path / "gguf"
    profiles_dir.mkdir()
    models_dir.mkdir()
    (models_dir / "real.gguf").write_bytes(b"x")
    (profiles_dir / "good.args").write_text("-m /models/real.gguf\n")
    (profiles_dir / "stale.args").write_text("-m /models/gone.gguf\n")
    (profiles_dir / "router.args").write_text("--models-dir /models\n")

    by_name = {p.name: p for p in load_profiles(profiles_dir, models_dir)}
    assert by_name["good"].issues == []
    assert by_name["stale"].issues == ["model not in registry: gone.gguf"]
    assert by_name["router"].issues == []


def test_telemetry_shape(tmp_path: Path) -> None:
    snap = telemetry.snapshot(tmp_path)
    assert snap["cpu"]["count"]
    assert snap["cpu"]["load1"] >= 0
    assert snap["memory"]["total"] > 0
    assert snap["data_disk"]["total"] > 0
    # no GPU on dev boxes/CI: shape must stay stable
    assert "gpu" in snap


# --- GPU power telemetry ----------------------------------------------------
#
# The 3090's power cap was lowered 350 -> 300 W after a PSU-suspected host crash,
# and nothing in this API could confirm the cap was in force or that the card
# ever reached it. A power claim you cannot read back is not a measurement.


def _fake_smi(monkeypatch: pytest.MonkeyPatch, stdout: str) -> None:
    """Pretend nvidia-smi exists and answers with `stdout`. No GPU required."""

    class _Done:
        def __init__(self, out: str) -> None:
            self.stdout = out

    # Patch the modules themselves, not telemetry's re-exported references:
    # `telemetry.shutil` is not an explicit export and mypy --strict rejects it.
    # `telemetry` does `import shutil`, so these are the same module objects.
    monkeypatch.setattr(shutil, "which", lambda _n: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: _Done(stdout))


def test_gpu_reports_power_draw_and_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_smi(
        monkeypatch,
        "NVIDIA GeForce RTX 3090, 24576, 13403, 95, 71, 289.42, 300.00, 350.00\n",
    )
    gpu = telemetry.gpu()
    assert gpu is not None
    g = gpu[0]
    assert g["power_draw_w"] == 289.42
    # The cap in force, and the ceiling it could be raised back to.
    assert g["power_limit_w"] == 300.00
    assert g["power_max_limit_w"] == 350.00
    # The pre-existing fields must survive the query change.
    assert g["memory_used_mib"] == 13403
    assert g["temperature_c"] == 71


def test_unsupported_power_field_is_none_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """`[N/A]` is what nvidia-smi returns for a field the card cannot report."""
    _fake_smi(monkeypatch, "NVIDIA GeForce RTX 3090, 24576, 1, 0, 36, [N/A], 300.00, 350.00\n")
    g = telemetry.gpu()[0]  # type: ignore[index]
    assert g["power_draw_w"] is None
    assert g["power_limit_w"] == 300.00
    assert g["memory_total_mib"] == 24576  # section still usable


def test_short_line_from_an_older_driver_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_smi(monkeypatch, "NVIDIA GeForce RTX 3090, 24576, 1, 0, 36\n")
    assert telemetry.gpu() == []


# --- model provenance registry ----------------------------------------------


def test_registry_records_and_reports_provenance(tmp_path: Path) -> None:
    reg = tmp_path / "models.json"
    registry.record(
        reg,
        "gemma.gguf",
        sha256="abc123",
        size_bytes=7,
        when="2026-08-09T00:00:00Z",
        source_repo="unsloth/gemma-4-12b-it-GGUF",
        revision="fc034cff",
        verified="sha256",
    )
    entry = registry.load(reg)["gemma.gguf"]
    assert entry["sha256"] == "abc123"
    assert entry["source_repo"] == "unsloth/gemma-4-12b-it-GGUF"
    assert entry["revision"] == "fc034cff"


def test_registry_survives_a_corrupt_file(tmp_path: Path) -> None:
    """A broken registry must not take the whole API down with it."""
    bad = tmp_path / "models.json"
    bad.write_text("{not json")
    assert registry.load(bad) == {}


def test_verify_flags_changed_missing_and_unrecorded(tmp_path: Path) -> None:
    models = tmp_path / "gguf"
    models.mkdir()
    reg = tmp_path / "models.json"
    (models / "swapped.gguf").write_bytes(b"new weights")
    (models / "unknown.gguf").write_bytes(b"never recorded")
    registry.record(reg, "swapped.gguf", sha256="stale-hash", size_bytes=99, when="t")
    registry.record(reg, "deleted.gguf", sha256="gone", size_bytes=1, when="t")

    rows = {r["name"]: r["status"] for r in registry.verify(models, reg, when="t")}
    assert rows["swapped.gguf"] == registry.CHANGED, "different bytes under the same name"
    assert rows["deleted.gguf"] == registry.MISSING
    assert rows["unknown.gguf"] == registry.UNRECORDED


def test_backfill_records_identity_but_never_invents_origin(tmp_path: Path) -> None:
    models = tmp_path / "gguf"
    models.mkdir()
    reg = tmp_path / "models.json"
    (models / "legacy.gguf").write_bytes(b"predates the download path")

    rows = registry.verify(models, reg, when="t", backfill=True)
    assert rows[0]["status"] == registry.RECORDED
    entry = registry.load(reg)["legacy.gguf"]
    assert entry["sha256"]
    assert entry["source_repo"] is None, "a hash is identity, not provenance"
    assert entry["revision"] is None
    # Now it verifies clean, and a later swap is detectable.
    assert registry.verify(models, reg, when="t")[0]["status"] == registry.OK
    (models / "legacy.gguf").write_bytes(b"swapped out from under us")
    assert registry.verify(models, reg, when="t")[0]["status"] == registry.CHANGED


def test_mismatches_is_size_only_and_skips_unrecorded(tmp_path: Path) -> None:
    models = tmp_path / "gguf"
    models.mkdir()
    reg = tmp_path / "models.json"
    (models / "a.gguf").write_bytes(b"12345")
    registry.record(reg, "a.gguf", sha256="x", size_bytes=999, when="t")
    (models / "b.gguf").write_bytes(b"unrecorded")
    out = registry.mismatches(models, reg)
    assert "a.gguf" in out
    assert "b.gguf" not in out, "no record is not the same as a bad record"
