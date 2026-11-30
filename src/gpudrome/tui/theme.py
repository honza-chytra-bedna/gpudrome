# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Machine Room as a Textual theme: warm enamel by day, anodised at night, one
signal orange."""

from textual.theme import Theme

DARK = Theme(
    name="machine-room",
    primary="#ff8a3d",
    secondary="#8cc6ee",
    accent="#ff8a3d",
    foreground="#e9e7df",
    background="#121314",
    surface="#1d1f20",
    panel="#292c2e",
    success="#7fdc7c",
    warning="#f2b84b",
    error="#ff8478",
    dark=True,
    variables={"line": "#43474a", "dim": "#aeaca2", "on-primary": "#1a0a00"},
)

LIGHT = Theme(
    name="machine-room-enamel",
    primary="#8f3000",
    secondary="#1d4c6e",
    accent="#8f3000",
    foreground="#1d1d1b",
    background="#d9d6ce",
    surface="#e9e6de",
    panel="#f6f4ee",
    success="#164a1d",
    warning="#663c00",
    error="#8a0d0d",
    dark=False,
    variables={"line": "#8f8b7f", "dim": "#43423d", "on-primary": "#fffaf4"},
)
