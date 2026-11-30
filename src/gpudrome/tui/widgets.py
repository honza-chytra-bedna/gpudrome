# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The board's own widgets."""

from textual.binding import Binding
from textual.widgets import Button, ListItem, ListView, Static


class Key(Button):
    """A clickable key hint: the same action as the key it names."""

    def __init__(self, key: str, label: str, action: str, classes: str = "") -> None:
        super().__init__(f"{key} {label}", classes=f"key {classes}", compact=True)
        self.action_name = action
        self.can_focus = False


class Row(ListItem):
    """One job, or (id starting "#") a section title the cursor skips."""

    def __init__(self, job_id: str, markup: str) -> None:
        self.body = Static(markup)
        title = job_id.startswith("#")
        super().__init__(self.body, disabled=title, classes="title" if title else "")
        self.job_id = job_id


class Rows(ListView):
    """A list whose rows are re-rendered in place, so the selection follows its
    job across refreshes."""

    BINDINGS = [  # noqa: RUF012 — Textual's declared class attribute
        Binding("j", "cursor_down", show=False),
        Binding("k", "cursor_up", show=False),
        Binding("enter", "screen.open", show=False),
    ]

    @property
    def job_id(self) -> str | None:
        child = self.highlighted_child
        return child.job_id if isinstance(child, Row) else None

    async def fill(self, items: list[tuple[str, str]], select: str | None = None) -> None:
        keep = select or self.job_id
        ids = [job_id for job_id, _ in items]
        rows = list(self.query(Row))
        if ids == [row.job_id for row in rows]:
            for row, (_, markup) in zip(rows, items, strict=True):
                row.body.update(markup)
        else:
            await self.clear()
            await self.extend([Row(job_id, markup) for job_id, markup in items])
        jobs = [i for i, job_id in enumerate(ids) if not job_id.startswith("#")]
        if jobs:
            self.index = ids.index(keep) if keep in ids else jobs[0]
