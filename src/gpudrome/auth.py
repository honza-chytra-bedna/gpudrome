# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Scoped bearer-token auth (requirements §4.4).

Tokens are static v1: ``tokens.json`` holds ``{name, token_sha256, scopes}``
entries — never plaintext. Fail-closed: no tokens file means every scoped
endpoint returns 403. The file is re-read per request (it is tiny), so minting
a token needs no restart.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


class Scope(StrEnum):
    READ = "read"  # telemetry, status, drift
    OPERATE = "operate"  # converge, lifecycle, job submit
    ADMIN = "admin"  # tokens, tenants, pinned mode, GC
    JOBS = "jobs"  # a project's token: submit/run/cancel ITS OWN GPU jobs (§4.9)


# Explicit hierarchy: admin ⊃ operate ⊃ jobs ⊃ read. An admin token can call every
# endpoint; a read token only the read ones.
_IMPLIES: dict[Scope, frozenset[Scope]] = {
    Scope.READ: frozenset({Scope.READ}),
    Scope.JOBS: frozenset({Scope.JOBS, Scope.READ}),
    Scope.OPERATE: frozenset({Scope.OPERATE, Scope.JOBS, Scope.READ}),
    Scope.ADMIN: frozenset({Scope.ADMIN, Scope.OPERATE, Scope.JOBS, Scope.READ}),
}


@dataclass(frozen=True)
class Actor:
    name: str
    scopes: frozenset[Scope]

    def grants(self, scope: Scope) -> bool:
        return any(scope in _IMPLIES[held] for held in self.scopes)


_bearer = HTTPBearer(auto_error=False)


def load_tokens(path: Path) -> dict[str, Actor]:
    """Map of sha256(token) -> Actor. Missing file -> empty map (fail closed)."""
    if not path.is_file():
        return {}
    entries = json.loads(path.read_text())
    return {
        e["token_sha256"]: Actor(name=e["name"], scopes=frozenset(Scope(s) for s in e["scopes"]))
        for e in entries
    }


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def require_scope(scope: Scope) -> Callable[..., Actor]:
    """FastAPI dependency enforcing *scope*; resolves the calling Actor."""

    def dep(
        request: Request,
        cred: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> Actor:
        if cred is None:
            raise HTTPException(status_code=401, detail="bearer token required")
        tokens = load_tokens(request.app.state.settings.tokens_file)
        actor = tokens.get(hash_token(cred.credentials))
        if actor is None:
            raise HTTPException(status_code=403, detail="unknown token")
        if not actor.grants(scope):
            raise HTTPException(status_code=403, detail=f"scope '{scope}' required")
        return actor

    return dep
