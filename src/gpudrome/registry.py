# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Model provenance: which model a served ``.gguf`` actually *is* (§4.1).

The requirement has always been a "GGUF/checkpoint store **with checksums**";
what existed was a directory listing. Profile validation checked a filename, so
replacing a file with different weights under the same name was invisible to
every surface, and every profile referencing it still validated clean.

That is not hypothetical. A box served ``gemma-4-12b-it-Q4_K_M.gguf`` with
sha256 ``43fec98c…`` while ``unsloth/gemma-4-12b-it-GGUF`` publishes
``0a270ec9…`` — the same quant, an earlier revision the publisher had since
replaced, and the box held no record of which one it had.

The download path already computes everything needed at promotion time and then
drops it into a *job* record, which describes a transfer rather than a served
artifact. This module keeps the same facts keyed by the file that is actually
being served.

Unknown provenance is **recorded as unknown**, never omitted: an absent entry is
indistinguishable from "not looked at yet", while ``source: null`` states the
gap and can be reported on.
"""

import json
from pathlib import Path
from typing import Any

from gpudrome.hf import sha256_of

# Verification outcomes, worst-first when reported.
CHANGED = "changed"  # on disk, recorded, and the bytes no longer match
MISSING = "missing"  # recorded, but the file is gone
UNRECORDED = "unrecorded"  # on disk with no record of what it is
RECORDED = "recorded"  # was unrecorded; a backfill just wrote its hash
OK = "ok"


def load(path: Path) -> dict[str, dict[str, Any]]:
    """The provenance map; missing or corrupt file -> empty (never raises)."""
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    models = doc.get("models") if isinstance(doc, dict) else None
    return models if isinstance(models, dict) else {}


def _save(path: Path, models: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"models": models}, indent=2, sort_keys=True))
    tmp.replace(path)  # atomic: a half-written registry is worse than none


def record(  # noqa: PLR0913 — provenance is irreducibly this many facts; all keyword-only
    path: Path,
    name: str,
    *,
    sha256: str,
    size_bytes: int,
    when: str,
    source_repo: str | None = None,
    revision: str | None = None,
    verified: str | None = None,
) -> dict[str, Any]:
    """Record what *name* is. Called at promotion, and by a backfill.

    *source_repo* / *revision* are None for anything that predates the verified
    download path — which is honest: nothing is known about such a file.
    """
    models = load(path)
    entry = {
        "sha256": sha256,
        "size_bytes": size_bytes,
        "source_repo": source_repo,
        "revision": revision,
        "verified": verified,
        "recorded_at": when,
    }
    models[name] = entry
    _save(path, models)
    return entry


def verify(
    models_dir: Path,
    registry_file: Path,
    *,
    when: str,
    backfill: bool = False,
    only: str | None = None,
) -> list[dict[str, Any]]:
    """Hash what is on disk and compare it to what we think it is.

    Deliberately explicit rather than folded into ``GET /api/models``: these are
    multi-gigabyte files and hashing one costs ~30 s, so it is an action a
    caller asks for, not a side effect of listing.

    With *backfill*, files with no record get one written from their current
    bytes. That is a claim about identity, not origin — the hash is measured,
    ``source_repo`` stays null — so it can never invent a provenance we do not
    have.
    """
    models = load(registry_file)
    out: list[dict[str, Any]] = []
    on_disk = sorted(models_dir.glob("*.gguf")) if models_dir.is_dir() else []
    seen = set()

    for file in on_disk:
        if only and file.name != only:
            continue
        seen.add(file.name)
        entry = models.get(file.name)
        digest = sha256_of(file)
        size = file.stat().st_size
        if entry is None:
            if backfill:
                record(registry_file, file.name, sha256=digest, size_bytes=size, when=when)
                out.append({"name": file.name, "status": RECORDED, "sha256": digest})
            else:
                out.append({"name": file.name, "status": UNRECORDED, "sha256": digest})
            continue
        if entry.get("sha256") != digest:
            out.append(
                {
                    "name": file.name,
                    "status": CHANGED,
                    "sha256": digest,
                    "recorded_sha256": entry.get("sha256"),
                }
            )
            continue
        out.append({"name": file.name, "status": OK, "sha256": digest})

    if only is None:
        for name in sorted(set(models) - seen):
            out.append(
                {
                    "name": name,
                    "status": MISSING,
                    "recorded_sha256": models[name].get("sha256"),
                }
            )

    severity = {CHANGED: 0, MISSING: 1, UNRECORDED: 2, RECORDED: 3, OK: 4}
    out.sort(key=lambda row: (severity.get(str(row["status"]), 9), row["name"]))
    return out


def mismatches(models_dir: Path, registry_file: Path) -> dict[str, str]:
    """Recorded-but-different files, by name -> reason. No hashing.

    Cheap enough for profile validation: it compares *size* only. A weight swap
    that preserves the byte count exactly will slip through here and be caught
    by ``verify`` instead — this is a fast tripwire, not the guarantee.
    """
    out: dict[str, str] = {}
    for name, entry in load(registry_file).items():
        file = models_dir / name
        if not file.is_file():
            continue
        recorded = entry.get("size_bytes")
        actual = file.stat().st_size
        if isinstance(recorded, int) and recorded != actual:
            out[name] = f"size differs from the registry: recorded {recorded}, on disk {actual}"
    return out
