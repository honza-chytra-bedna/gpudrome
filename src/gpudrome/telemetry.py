# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Live box telemetry (requirements §4.3): CPU, RAM, /data disk, GPU-if-present,
and a short in-memory GPU history for a board's graphs.

GPU section is ``None`` while there is no GPU or no ``nvidia-smi`` — the API
shape does not change when one arrives.
"""

import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_MEMINFO = Path("/proc/meminfo")
_GPU_FIELDS = 8  # how many columns the --query-gpu below asks for


def _meminfo() -> dict[str, int]:
    """MemTotal/MemAvailable in bytes (zeros on non-Linux, e.g. tests on mac)."""
    values = {}
    if _MEMINFO.is_file():
        for line in _MEMINFO.read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(rest.split()[0]) * 1024
    return {"total": values.get("MemTotal", 0), "available": values.get("MemAvailable", 0)}


def _num(raw: str) -> float | None:
    """A telemetry field that nvidia-smi may not support on this card.

    Unsupported fields come back as ``[N/A]`` (and ``[Not Supported]`` on some
    driver versions) rather than as an error, so a plain float() would raise and
    take the whole GPU section down with it. Return None and keep the shape.
    """
    try:
        return float(raw)
    except ValueError:
        return None


def gpu() -> list[dict[str, Any]] | None:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    # power.draw is what the board is pulling now; power.limit is the cap in
    # force; power.max_limit is the ceiling that cap could be raised back to.
    # Without all three, a claim like "we run the 3090 at 300 W" cannot be read
    # back from this API -- which is exactly the state the 2026-08-11
    # power-limit question found us in.
    query = (
        "name,memory.total,memory.used,utilization.gpu,temperature.gpu,"
        "power.draw,power.limit,power.max_limit"
    )
    try:
        out = subprocess.run(  # noqa: S603 — fixed argv, absolute path from which()
            [smi, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.stdout.strip().splitlines():
        fields = [v.strip() for v in line.split(",")]
        if len(fields) < _GPU_FIELDS:  # an older driver answering a shorter query
            continue
        name, mem_total, mem_used, util, temp, draw, limit, max_limit = fields[:8]
        gpus.append(
            {
                "name": name,
                "memory_total_mib": int(mem_total),
                "memory_used_mib": int(mem_used),
                "utilization_pct": int(util),
                "temperature_c": int(temp),
                "power_draw_w": _num(draw),
                "power_limit_w": _num(limit),
                "power_max_limit_w": _num(max_limit),
            }
        )
    return gpus


HISTORY_INTERVAL_S = 5.0
HISTORY_SAMPLES = 720  # one hour
_HISTORY_FIELDS = (
    "name",
    "utilization_pct",
    "temperature_c",
    "power_draw_w",
    "power_limit_w",
    "memory_used_mib",
    "memory_total_mib",
)


class GpuHistory:
    """A ring buffer of GPU readings, filled by one daemon thread. Memory only: a
    restart empties it, and nothing here touches serving (§4.6)."""

    def __init__(
        self,
        probe: Callable[[], list[dict[str, Any]] | None] | None = None,
        *,
        clock: Callable[[], float] = time.time,
        interval_s: float = HISTORY_INTERVAL_S,
        capacity: int = HISTORY_SAMPLES,
    ) -> None:
        self._probe = probe
        self._clock = clock
        self.interval_s = interval_s
        self._samples: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> None:
        """Take one reading. A failed one is kept as a gap (``gpus: null``)."""
        gpus = None
        try:
            found = (self._probe or gpu)()
            if found is not None:
                gpus = [
                    {"index": n, **{k: card[k] for k in _HISTORY_FIELDS}}
                    for n, card in enumerate(found)
                ]
        except Exception as exc:  # whatever went wrong, the sampler goes on
            log.warning("gpu sample failed: %s", type(exc).__name__)
        with self._lock:
            self._samples.append({"ts": self._clock(), "gpus": gpus})

    def view(self, since: float | None = None) -> dict[str, Any]:
        """Samples oldest first, only those newer than *since* when given."""
        with self._lock:
            samples = [s for s in self._samples if since is None or s["ts"] > since]
        return {
            "now": self._clock(),
            "interval_s": self.interval_s,
            "capacity": self._samples.maxlen,
            "samples": samples,
        }

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="gpu-history", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            # Longer than nvidia-smi's own timeout above.
            self._thread.join(timeout=6)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)


ROOT_DISK_WARN_PCT = 80  # the 40G root disk is system-only; anything growing there is a leak


def _disk(path: Path) -> dict[str, Any] | None:
    if not path.is_dir():
        return None
    d = shutil.disk_usage(path)
    return {
        "total": d.total,
        "used": d.used,
        "free": d.free,
        "used_pct": round(100 * d.used / d.total, 1),
    }


def snapshot(data_root: Path) -> dict[str, Any]:
    load1, load5, load15 = os.getloadavg()
    root_disk = _disk(Path("/"))
    warnings = []
    if root_disk and root_disk["used_pct"] >= ROOT_DISK_WARN_PCT:
        # The 2026-07-22 lesson: docker AND containerd roots silently landed on
        # the root disk and filled it during image builds. Both belong on /data
        # (bootstrap preconfigures; deploy/migrate-*-root.sh fixes live boxes).
        warnings.append(
            f"root disk {root_disk['used_pct']}% full — system-only disk; "
            "check for stores that belong on /data (docker/containerd roots, logs)"
        )
    return {
        "cpu": {"count": os.cpu_count(), "load1": load1, "load5": load5, "load15": load15},
        "memory": _meminfo(),
        "data_disk": _disk(data_root),
        "root_disk": root_disk,
        "warnings": warnings,
        "gpu": gpu(),
    }
