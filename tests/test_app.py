# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Skeleton tests: liveness + the /data-layout gate."""

from pathlib import Path

from fastapi.testclient import TestClient

from gpudrome.app import DATA_SKELETON, create_app, data_layout_ok


def test_healthz_reports_identity() -> None:
    client = TestClient(create_app())
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "gpudrome"
    assert body["rev"]
    assert body["root"]


def test_data_layout_check(tmp_path: Path) -> None:
    assert not data_layout_ok(tmp_path)
    for d in DATA_SKELETON:
        (tmp_path / d).mkdir(parents=True)
    assert data_layout_ok(tmp_path)
