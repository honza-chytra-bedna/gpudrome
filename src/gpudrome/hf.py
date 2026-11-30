# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The Hugging Face seam — search, file metadata, and the byte transfer
(requirements §4.2, the ``download`` job type; §3 lists "HF browse + background
downloads with progress" as an old-wrapper capability the manager must not lose).

Metadata comes from ``huggingface_hub``: typed calls, not a shell-out to the
``hf`` binary, because §4.2 rules out a shell-string surface and progress would
otherwise have to be scraped from stdout.

The transfer itself is a plain ``httpx`` stream rather than ``hf_hub_download``,
for three things the library's cache does not give us:

* a ``.part`` name that can never be mistaken for a model — the manager's own
  incident: a truncated 51 GB shard set sat in ``models/gguf/`` for three days
  and was invisible to every surface;
* byte-level progress for the job record;
* cooperative cancel.

The token is box-local (``/data/registry/hf.token``, 0600 — never in git) and
only matters for **gated** repos; the public GGUF publishers need none. A gated
repo also needs its licence accepted on the website by the account that owns
the token: a token alone does not open ``google/gemma-*`` or ``meta-llama/*``.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import HfApi, hf_hub_url

_CHUNK = 4 * 1024 * 1024
# A stalled CDN must fail the job rather than hang it forever; there is
# deliberately no total timeout, since a 30 GB pull legitimately runs for hours.
_TIMEOUT = httpx.Timeout(None, connect=10.0, read=60.0)


class HFError(RuntimeError):
    """Anything that went wrong talking to Hugging Face, already human-readable."""


class TransferCancelledError(RuntimeError):
    """Raised out of the transfer loop when the job was cancelled."""


def read_token(path: Path) -> str | None:
    """The box-local HF token, or None when absent/empty.

    Absent is a normal state, not an error: public repos need no token, so the
    whole download path works unauthenticated.
    """
    if not path.is_file():
        return None
    return path.read_text().strip() or None


def token_permissions_warning(path: Path) -> str | None:
    """Flag a token file readable beyond its owner.

    Not hypothetical: the file landed 0664 on the live box, so every account on
    it could read the credential, and nothing anywhere would have said so.
    """
    if not path.is_file():
        return None
    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        return f"{path} is {mode:04o} — a token file should be 0600 (chmod 600 {path})"
    return None


def _api(token: str | None) -> HfApi:
    return HfApi(token=token)


def _wrap(exc: Exception, what: str) -> HFError:
    """Turn a huggingface_hub exception into something an operator can act on."""
    name = type(exc).__name__
    if name in ("GatedRepoError", "RepositoryNotFoundError"):
        return HFError(
            f"{what}: repo is gated, private, or does not exist ({name}). "
            "A gated repo needs BOTH a token in /data/registry/hf.token and the "
            "licence accepted on huggingface.co by that token's account."
        )
    if name == "EntryNotFoundError":
        return HFError(f"{what}: no such file in the repo ({name})")
    return HFError(f"{what}: {name}: {exc}")


def search(query: str, *, limit: int = 20, token: str | None = None) -> list[dict[str, Any]]:
    """Repos matching *query*, GGUF-tagged only, most-downloaded first."""
    try:
        models = list(
            _api(token).list_models(search=query, filter="gguf", limit=limit, sort="downloads")
        )
    except Exception as exc:  # the library raises a wide family; all become HFError
        raise _wrap(exc, f"search {query!r}") from exc
    return [
        {
            "repo": m.id,
            "downloads": m.downloads,
            "likes": m.likes,
            "updated": m.last_modified.isoformat() if m.last_modified else None,
        }
        for m in models
    ]


def repo_files(
    repo: str, *, token: str | None = None, suffixes: tuple[str, ...] = (".gguf",)
) -> list[dict[str, Any]]:
    """Every file in *repo* ending in one of *suffixes*, with size and LFS sha256.

    The sha256 is what makes verification possible, and it is why a listing
    call precedes every download rather than the job trusting a byte count.
    *suffixes* comes from the download kind (``settings.MODEL_KINDS``).
    """
    try:
        info = _api(token).model_info(repo, files_metadata=True)
    except Exception as exc:  # see search()
        raise _wrap(exc, f"list {repo!r}") from exc
    out = []
    for sib in info.siblings or []:
        if not sib.rfilename.endswith(suffixes):
            continue
        lfs = getattr(sib, "lfs", None)
        out.append(
            {
                "filename": sib.rfilename,
                "size_bytes": sib.size,
                "sha256": getattr(lfs, "sha256", None) if lfs else None,
            }
        )
    return sorted(out, key=lambda f: str(f["filename"]))


def file_url(repo: str, filename: str) -> str:
    url: str = hf_hub_url(repo_id=repo, filename=filename)
    return url


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def stream_to_file(
    url: str,
    dest: Path,
    *,
    token: str | None = None,
    on_progress: Callable[[int], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> int:
    """Stream *url* into *dest*, returning the byte count.

    *dest* is expected to be the ``.part`` path: the caller promotes it only
    after verifying. Raises :class:`TransferCancelledError` when *is_cancelled*
    goes true — the partial file is the caller's to clean up.
    """
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    written = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with (
            httpx.Client(timeout=_TIMEOUT, follow_redirects=True) as client,
            client.stream("GET", url, headers=headers) as resp,
        ):
            if resp.status_code >= httpx.codes.BAD_REQUEST:
                resp.read()
                raise HFError(f"download failed: HTTP {resp.status_code} {resp.text[:200]}")
            with dest.open("wb") as fh:
                for chunk in resp.iter_bytes(_CHUNK):
                    if is_cancelled is not None and is_cancelled():
                        raise TransferCancelledError
                    fh.write(chunk)
                    written += len(chunk)
                    if on_progress is not None:
                        on_progress(written)
    except httpx.HTTPError as exc:
        raise HFError(f"download failed: {type(exc).__name__}: {exc}") from exc
    return written
