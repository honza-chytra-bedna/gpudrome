# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The modal screens: something to read, or a change to confirm."""

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static

from gpudrome.tui import wire
from gpudrome.tui.model import TOP_PRIORITY, Job, Queue
from gpudrome.tui.render import cls_tag, esc


class Info(ModalScreen[None]):
    BINDINGS = [  # noqa: RUF012 — Textual's declared class attribute
        Binding("escape", "dismiss", "close"),
        Binding("q", "dismiss", show=False),
    ]

    def __init__(self, title: str, markup: str) -> None:
        super().__init__()
        self.title_text, self.markup = title, markup

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog") as box:
            box.border_title = esc(self.title_text)
            yield Static(self.markup)
            yield Button("esc  close", id="close", compact=True, classes="choice")

    def on_mount(self) -> None:
        self.query_one("#close", Button).focus(scroll_visible=False)

    @on(Button.Pressed)
    def close(self) -> None:
        self.dismiss()


class Confirm(ModalScreen[str | None]):
    """Dismisses with None (nothing happens) or the confirmed "why", maybe empty.
    The focus starts on the way out, so a stray Enter changes nothing."""

    BINDINGS = [  # noqa: RUF012
        Binding("escape", "dismiss(None)", "cancel"),
        Binding("y", "yes", "confirm"),
        Binding("up", "app.focus_previous", show=False),
        Binding("down", "app.focus_next", show=False),
    ]

    def __init__(self, title: str, markup: str, yes: str, ask_why: bool = False) -> None:
        super().__init__()
        self.title_text, self.markup, self.yes, self.ask_why = title, markup, yes, ask_why

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="dialog") as box:
            box.border_title = esc(self.title_text)
            yield Static(self.markup)
            if self.ask_why:
                yield Input(placeholder="why: one word, optional (⏎ bumps)", id="why", compact=True)
                yield Static("", id="why-error")
            yield Button(f"y  {self.yes}", id="yes", compact=True, classes="choice")
            yield Button("esc  keep as is", id="no", compact=True, classes="choice")

    def on_mount(self) -> None:
        self.query_one("#no", Button).focus(scroll_visible=False)

    def action_yes(self) -> None:
        why = self.query_one("#why", Input).value.strip() if self.ask_why else ""
        if why and not wire.WHY.fullmatch(why):
            self.query_one("#why-error", Static).update(
                "[$error]no spaces: letters, digits and . _ / # - (80 at most)[/]"
            )
            return
        self.dismiss(why)

    # Reached only by moving into the field on purpose.
    @on(Input.Submitted)
    @on(Button.Pressed, "#yes")
    def pressed_yes(self) -> None:
        self.action_yes()

    @on(Button.Pressed, "#no")
    def pressed_no(self) -> None:
        self.dismiss(None)


def bump_dialog(job: Job, queue: Queue) -> Confirm:
    below = [
        j for j in queue.running() if j.priority > TOP_PRIORITY and not j.bump and j.id != job.id
    ]
    asked = [esc(j.type) for j in below if not j.sealed]
    sealed = [esc(j.type) for j in below if j.sealed]
    lines = [f"[b]{esc(job.type)}[/] · {esc(job.owner)} {cls_tag(job.priority)}", ""]
    if job.active:
        lines.append(
            "It is running. Bumped, it comes ahead of the whole queue: only transcription"
            " and interactive may make it yield."
        )
    else:
        lines.append(
            "Moves it to the [b]front of the whole queue[/]; transcription and interactive"
            " still come first."
        )
    lines.append(
        "Running P2-P4 jobs that are not sealed, exclusive ones too, are asked to"
        " [b]yield between items[/] to make room"
        + (f". Running now: {', '.join(asked)}." if asked else ".")
    )
    if sealed:
        lines.append(f"[$error]Sealed, never interrupted:[/] {', '.join(sealed)}.")
    if job.queued and job.wait_reason:
        lines.append(f"[$warning]It waits now: {esc(job.wait_reason.replace('-', ' '))}.[/]")
    lines.append("Lasts until the job is done (safety cap, 12 h by default), or until undone.")
    # The ledger takes no "why" for a counters-only job.
    return Confirm(f"BUMP {job.id}", "\n".join(lines), "bump it", ask_why=not job.counters_only)


def unbump_dialog(job: Job) -> Confirm:
    text = (
        f"[b]{esc(job.type)}[/] · {esc(job.owner)}\n\n"
        f"It goes back to its place as {cls_tag(job.priority)}."
    )
    return Confirm(f"UNDO BUMP {job.id}", text, "undo the bump")
