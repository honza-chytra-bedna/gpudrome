# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Confirm two-step for disruptive operations (requirements §4.4).

The successor of ``make ... CONFIRM=1``: a first call without ``X-Confirm``
returns 409 + a short-lived HMAC token bound to the exact action; repeating
the call with that token proceeds. Tokens live ~2-4 minutes (current + previous
time window), long enough for a human, too short to script around casually.
"""

import hmac
import secrets
import time
from hashlib import sha256
from pathlib import Path

WINDOW_S = 120


def _secret(path: Path) -> bytes:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(secrets.token_bytes(32))
        path.chmod(0o600)
    return path.read_bytes()


def _token_for_window(secret: bytes, action: str, window: int) -> str:
    return hmac.new(secret, f"{action}:{window}".encode(), sha256).hexdigest()[:16]


def make_token(secret_file: Path, action: str) -> str:
    window = int(time.time() // WINDOW_S)
    return _token_for_window(_secret(secret_file), action, window)


def check_token(secret_file: Path, action: str, token: str) -> bool:
    secret = _secret(secret_file)
    window = int(time.time() // WINDOW_S)
    return any(
        hmac.compare_digest(_token_for_window(secret, action, w), token)
        for w in (window, window - 1)
    )
