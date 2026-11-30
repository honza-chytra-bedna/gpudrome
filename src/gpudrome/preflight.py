# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""GPU preflight: will this start fit on the card as it is *now*?

A spec may declare ``vram_gb``. Before a GPU container starts the API compares it
to the free VRAM ``nvidia-smi`` reports and, if it does not fit, REFUSES and
says which running instances hold the GPU. It never stops anything itself:
what serves is a decision for a human, through ``gdr stop``'s confirm two-step —
a batch job that quietly evicted the model behind a demo would be the worse
failure by far.
"""

from typing import Any

from gpudrome import engine

MIB_PER_GB = 1024


def check(
    spec: engine.ServiceSpec, gpus: list[dict[str, Any]] | None, running: list[engine.Instance]
) -> dict[str, Any] | None:
    """None when the start may proceed, else the refusal detail.

    Proceeds unchecked (None) when the spec declares no ``vram_gb``, is not a
    GPU spec, or the box reports no readable GPU: an absent number cannot prove
    a shortfall, and a start that really cannot get a GPU fails loudly in docker.
    """
    if not spec.gpu or spec.vram_gb is None or not gpus:
        return None
    # `--gpus all` lands on whichever card has room; judge by the roomiest.
    free_mib = max(g["memory_total_mib"] - g["memory_used_mib"] for g in gpus)
    need_mib = int(spec.vram_gb * MIB_PER_GB)
    if free_mib >= need_mib:
        return None
    holders = sorted(
        i.name for i in running if i.state == "running" and i.gpu and i.name != spec.name
    )
    free_gb = free_mib / MIB_PER_GB
    if holders:
        hint = "stop one first: " + ", ".join(f"`gdr stop {h}`" for h in holders)
    else:
        hint = "no managed instance holds the GPU; something outside the manager does"
    return {
        "gpu_preflight_failed": True,
        "needs_gb": spec.vram_gb,
        "free_gb": round(free_gb, 1),
        "gpu_holders": holders,
        "message": f"{spec.name} needs {spec.vram_gb:g} GB of VRAM, {free_gb:.1f} GB free — {hint}",
    }
