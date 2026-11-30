# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The GPU dispatcher's **job lane** (requirements §4.9):
long item-list jobs run by workers on the client side, under leases they give up
only between items.

``spec`` is the typed surface, ``policy`` and ``predict`` are pure, ``store`` is
the sqlite state, ``service`` ties them to the engine seam and the request lane,
``api`` is the ``/api/gpu`` router in the manager (control plane, never in the
data path). Nothing here runs a client's code or sees an item's content.
"""
