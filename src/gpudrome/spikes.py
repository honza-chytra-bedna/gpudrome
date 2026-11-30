# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Spike file staging: move files in and out of ``/data/spikes/<spike>/`` through
the API, so a lane never needs ssh to feed or collect a batch run.

Everything here is about CONFINEMENT. A caller names a spike and a relative
path; whatever it sends must land inside that one spike's directory, whatever
the path contains. Refused outright: absolute paths, ``..`` or empty/``.``
segments, backslashes, NUL, and any path that crosses a symlink (a batch
container with the tree mounted read-write can create one, and following it
would turn a staging call into a read or write anywhere the manager can reach).
Writes also open with ``O_NOFOLLOW`` so a link planted after the check still
cannot be written through.
"""

import hashlib
import os
import re
from pathlib import Path
from typing import Any

SPIKE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
LIST_LIMIT = 5000
_CHUNK = 1024 * 1024


class SpikePathError(ValueError):
    """A spike name or path that does not stay inside its spike directory."""


def spike_root(spikes_dir: Path, spike: str, *, create: bool = False) -> Path:
    if not SPIKE_NAME.fullmatch(spike) or spike in (".", ".."):
        raise SpikePathError(f"bad spike name: {spike!r}")
    if spikes_dir.is_symlink():
        raise SpikePathError("spikes directory is a symlink")
    root = spikes_dir / spike
    if root.is_symlink():
        raise SpikePathError(f"spike directory is a symlink: {spike}")
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def clean_rel(rel: str) -> tuple[str, ...]:
    """The path segments of *rel*, or SpikePathError."""
    if not rel or "\0" in rel or "\\" in rel:
        raise SpikePathError(f"path must be non-empty, without backslash or NUL: {rel!r}")
    # An absolute path splits to a leading empty segment, so "/etc/passwd" is
    # refused by the segment rule below along with "a//b".
    parts = tuple(rel.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise SpikePathError(f"path may not contain empty, '.' or '..' segments: {rel!r}")
    return parts


def resolve(root: Path, rel: str) -> Path:
    """*rel* under *root*, with no symlink anywhere on the way (final one included)."""
    current = root
    for part in clean_rel(rel):
        current = current / part
        if current.is_symlink():
            raise SpikePathError(f"path crosses a symlink: {rel!r}")
    root_real = root.resolve()
    if not current.resolve().is_relative_to(root_real):  # belt and suspenders
        raise SpikePathError(f"path escapes the spike directory: {rel!r}")
    return current


class AtomicWriter:
    """Receive a file chunk by chunk, publish it by rename on ``commit``.

    Measures what was actually written (size and sha256), enforces *max_bytes*
    as bytes arrive, and removes the ``.lm-part`` file on any failure — a
    half-uploaded input must never sit where a batch container would read it.
    """

    def __init__(self, target: Path, max_bytes: int) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        self.target = target
        self.tmp = target.with_name(target.name + ".lm-part")
        self.max_bytes = max_bytes
        self.size = 0
        self._digest = hashlib.sha256()
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
        self._fh = os.fdopen(os.open(self.tmp, flags, 0o644), "wb")

    def write(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if self.size > self.max_bytes:
            raise SpikePathError(f"file exceeds the {self.max_bytes}-byte cap")
        self._digest.update(chunk)
        self._fh.write(chunk)

    def commit(self) -> tuple[int, str]:
        self._fh.close()
        self.tmp.replace(self.target)
        return self.size, self._digest.hexdigest()

    def abort(self) -> None:
        self._fh.close()
        self.tmp.unlink(missing_ok=True)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def listing(root: Path, sub: str | None = None) -> tuple[list[dict[str, Any]], bool]:
    """Regular files under *root* (or *sub*), without following symlinks.

    Returns ``(entries, truncated)``. Symlinks are skipped rather than listed:
    a name here is a promise that ``get`` will serve it.
    """
    base = resolve(root, sub) if sub else root
    if not base.is_dir():
        return [], False
    entries: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink() or name.endswith(".lm-part"):
                continue
            if len(entries) >= LIST_LIMIT:
                return entries, True
            st = path.stat()
            entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size_bytes": st.st_size,
                    "mtime": int(st.st_mtime),
                }
            )
    return entries, False
