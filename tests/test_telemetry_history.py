# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The GPU history ring buffer (§4.3). No real ``nvidia-smi``."""

import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient

from gpudrome import telemetry
from tests.conftest import READ_TOKEN, auth

URL = "/api/gpu/history/telemetry"

CARD: dict[str, Any] = {
    "name": "Synthetic 24G",
    "memory_total_mib": 24576,
    "memory_used_mib": 21000,
    "utilization_pct": 97,
    "temperature_c": 66,
    "power_draw_w": 289.5,
    "power_limit_w": 300.0,
    "power_max_limit_w": 350.0,
}


class Ticks:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        self.now += 5
        return self.now


def history(**kwargs: Any) -> telemetry.GpuHistory:
    kwargs.setdefault("probe", lambda: [dict(CARD)])
    return telemetry.GpuHistory(clock=Ticks(), **kwargs)


def test_it_keeps_an_hour_at_five_seconds_and_drops_the_oldest() -> None:
    ring = history()
    for _ in range(725):
        ring.sample()
    view = ring.view()
    assert (view["interval_s"], view["capacity"]) == (5.0, 720)
    stamps = [s["ts"] for s in view["samples"]]
    assert len(stamps) == 720
    assert stamps == sorted(stamps)
    assert stamps[0] == 1000 + 5 * 6


def test_a_sample_holds_load_temperature_power_and_vram() -> None:
    ring = history()
    ring.sample()
    assert ring.view()["samples"][0]["gpus"] == [
        {
            "index": 0,
            "name": "Synthetic 24G",
            "utilization_pct": 97,
            "temperature_c": 66,
            "power_draw_w": 289.5,
            "power_limit_w": 300.0,
            "memory_used_mib": 21000,
            "memory_total_mib": 24576,
        }
    ]


def test_since_returns_only_newer_samples() -> None:
    ring = history()
    for _ in range(3):
        ring.sample()
    first = ring.view()["samples"][0]["ts"]
    assert [s["ts"] for s in ring.view(since=first)["samples"]] == [first + 5, first + 10]


def test_a_failed_reading_is_a_gap_not_a_crash() -> None:
    def broken() -> list[dict[str, Any]]:
        raise ValueError("[N/A]")

    for probe in (broken, lambda: None):
        ring = history(probe=probe)
        ring.sample()
        assert ring.view()["samples"][0]["gpus"] is None


def test_the_sampler_runs_by_itself_and_stops() -> None:
    seen = threading.Semaphore(0)

    def probe() -> None:
        seen.release()

    ring = telemetry.GpuHistory(probe=probe, interval_s=0.01)
    ring.start()
    ring.start()  # one thread, however often it is asked
    assert all(seen.acquire(timeout=2) for _ in range(3))
    ring.stop()
    assert not ring.running


def test_the_manager_samples_for_as_long_as_it_runs(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampled = threading.Event()

    def probe() -> list[dict[str, Any]]:
        sampled.set()
        return [dict(CARD)]

    monkeypatch.setattr(telemetry, "gpu", probe)
    with client:
        ring = client.app.state.gpu_history  # type: ignore[attr-defined]
        assert sampled.wait(timeout=2)
        assert ring.running
        got = client.get(URL, headers=auth(READ_TOKEN)).json()
        assert got["samples"][0]["gpus"][0]["utilization_pct"] == 97
    assert not ring.running


def test_the_endpoint_needs_a_read_token_and_honours_since(client: TestClient) -> None:
    ring = history()
    ring.sample()
    ring.sample()
    client.app.state.gpu_history = ring  # type: ignore[attr-defined]
    assert client.get(URL).status_code == 401
    got = client.get(URL, headers=auth(READ_TOKEN)).json()
    assert len(got["samples"]) == 2
    assert got["now"] > got["samples"][-1]["ts"]
    newer = client.get(URL, params={"since": got["samples"][0]["ts"]}, headers=auth(READ_TOKEN))
    assert len(newer.json()["samples"]) == 1
