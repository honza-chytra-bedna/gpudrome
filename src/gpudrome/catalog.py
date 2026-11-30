# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Provenance of the catalog checkout (requirements §4.1).

Profiles are "versioned in git, one canonical store" — but the box holds a
*copy* of that store, and every drift/converge answer is only as truthful as
the copy. When the copy is stale, drift compares reality against a stale
reference, truthfully reports "no changes", and the operator reads it as
"matches the repo". Those are different statements; nothing in the output used
to tell them apart. This module makes the reference itself reportable.

Nothing here touches the network. ``behind`` is measured against the
remote-tracking ref left by the last fetch, and ``fetched_at`` says how old
that measurement is — a staleness indicator that can itself go silently stale
would just move the bug up a level. Fetching is a separate, explicit act
(:func:`sync`), never a side effect of asking a question.
"""

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Git should answer instantly on a local checkout; a hang here would stall the
# read path, so every call is bounded.
_TIMEOUT_S = 10
# Enough to see the shape of the mess without turning a status call into a dump.
_MAX_REPORTED_PATHS = 20


class CatalogError(RuntimeError):
    """A catalog git operation failed (mirrors engine.EngineError's role)."""


def _git(configs_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run git in the catalog checkout. Never raises on non-zero — callers
    decide, because "no upstream configured" is a normal state to report, not
    an error to propagate."""
    return subprocess.run(  # noqa: S603 — fixed argv, no shell, no user input
        ["git", "-C", str(configs_dir), *args],  # noqa: S607 — git from PATH
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        check=False,
    )


def _ok(configs_dir: Path, *args: str) -> str | None:
    proc = _git(configs_dir, *args)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _dirt(configs_dir: Path, upstream: str | None) -> list[str]:
    """Paths that make this checkout untrustworthy as a reference.

    Two kinds, and the distinction matters:

    * a **tracked** file modified locally — the box is reconciling toward
      something that is not in git;
    * an **untracked** file that shadows a path which exists upstream — the
      exact shape that bit us on 2026-07-27: ``czech-gemma-12b.args`` sat
      untracked over a tracked path, so it never updated and ``git pull``
      would have refused to overwrite it.

    A purely box-local file (no upstream counterpart) is *not* dirt here. It is
    worth cleaning up, but it does not corrupt the reference, and flagging it
    would make the signal noisy enough to ignore — which is how the original
    bug survived.
    """
    # Deliberately NOT via _ok(): porcelain v1 is fixed-width ("XY PATH") and an
    # unstaged modification leads with a space, so stripping the output would
    # mangle the first line's status code and silently drop every other
    # modified file. Parse by column, exactly as the format specifies.
    proc = _git(configs_dir, "status", "--porcelain", "--untracked-files=all")
    if proc.returncode != 0 or not proc.stdout:
        return []
    tracked_upstream: set[str] = set()
    if upstream:
        listing = _ok(configs_dir, "ls-tree", "-r", "--name-only", upstream)
        tracked_upstream = set(listing.splitlines()) if listing else set()
    dirty = []
    for line in proc.stdout.splitlines():
        if len(line) < 4:  # noqa: PLR2004 — "XY " + at least one path char
            continue
        code, path = line[:2], line[3:]
        # Renames read "R  old -> new"; the destination is what is on disk.
        _, sep, dest = path.partition(" -> ")
        path = (dest if sep else path).strip('"')
        if code == "??":
            if path in tracked_upstream:
                dirty.append(f"{path} (untracked, shadows a tracked path)")
        else:
            dirty.append(f"{path} ({code.strip()})")
    return sorted(dirty)


def _fetched_at(configs_dir: Path) -> str | None:
    """When origin was last fetched, from FETCH_HEAD's mtime."""
    git_dir = _ok(configs_dir, "rev-parse", "--git-dir")
    if not git_dir:
        return None
    fetch_head = Path(git_dir)
    if not fetch_head.is_absolute():
        fetch_head = configs_dir / git_dir
    fetch_head = fetch_head / "FETCH_HEAD"
    if not fetch_head.is_file():
        return None
    return datetime.fromtimestamp(fetch_head.stat().st_mtime, tz=UTC).isoformat()


def provenance(configs_dir: Path) -> dict[str, Any]:
    """What the box is reconciling toward, and how much to trust it.

    Read-only and offline. Returns ``present: False`` rather than raising when
    the catalog is missing or is not a git checkout — an unmanaged catalog is a
    state to report loudly, not an exception to swallow.
    """
    if not configs_dir.is_dir() or _ok(configs_dir, "rev-parse", "--git-dir") is None:
        # NOT dirty: "git was never set up here" is a deployment state (fresh
        # box, tests), not an unreviewed local edit. It is still very much
        # stale — reported loudly — but it must not trip converge's dirty
        # refusal, which exists to catch edits nobody reviewed.
        return {
            "present": False,
            "rev": None,
            "branch": None,
            "upstream": None,
            "dirty": False,
            "dirty_paths": [],
            "behind": None,
            "fetched_at": None,
            "stale": True,
            "reason": "catalog is not a git checkout — its contents are unversioned",
        }

    rev = _ok(configs_dir, "rev-parse", "--short", "HEAD")
    branch = _ok(configs_dir, "rev-parse", "--abbrev-ref", "HEAD")
    upstream = _ok(configs_dir, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
    # Local-only: counts against the ref the LAST fetch left behind.
    behind_raw = _ok(configs_dir, "rev-list", "--count", "HEAD..@{upstream}") if upstream else None
    behind = int(behind_raw) if behind_raw and behind_raw.isdigit() else None
    dirty_paths = _dirt(configs_dir, upstream)

    reasons = []
    if upstream is None:
        reasons.append("no upstream configured — nothing to compare against")
    if behind:
        reasons.append(f"{behind} commit(s) behind {upstream}")
    if dirty_paths:
        reasons.append(f"{len(dirty_paths)} local modification(s) shadowing git")

    return {
        "present": True,
        "rev": rev,
        "branch": branch,
        "upstream": upstream,
        "dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths[:_MAX_REPORTED_PATHS],
        "behind": behind,
        "fetched_at": _fetched_at(configs_dir),
        "stale": bool(reasons),
        "reason": "; ".join(reasons) or None,
    }


def sync(configs_dir: Path) -> dict[str, Any]:
    """Fetch origin and hard-reset the catalog to its upstream ref.

    Hard reset rather than merge/rebase deliberately: the box is a *replica*,
    not a place where config is authored. Anything that would conflict is by
    definition a local edit nobody reviewed, and silently preserving it is what
    produced the drift this endpoint exists to end. Box-local files with no
    upstream counterpart survive (reset does not touch untracked paths) — they
    are reported so they can be cleaned up deliberately.
    """
    before = provenance(configs_dir)
    if not before["present"]:
        raise CatalogError(f"catalog at {configs_dir} is not a git checkout")

    fetched = _git(configs_dir, "fetch", "--prune", "origin")
    if fetched.returncode != 0:
        raise CatalogError(f"git fetch failed: {fetched.stderr.strip() or 'unknown error'}")

    upstream = _ok(configs_dir, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
    if not upstream:
        raise CatalogError("catalog has no upstream branch configured")

    reset = _git(configs_dir, "reset", "--hard", upstream)
    if reset.returncode != 0:
        raise CatalogError(f"git reset failed: {reset.stderr.strip() or 'unknown error'}")

    after = provenance(configs_dir)
    return {
        "synced": True,
        "before": {"rev": before["rev"], "dirty": before["dirty"], "behind": before["behind"]},
        "after": {"rev": after["rev"], "dirty": after["dirty"], "behind": after["behind"]},
        "changed": before["rev"] != after["rev"],
        "catalog": after,
    }
