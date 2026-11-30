# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Textual markup for the board's pieces: pure functions of the model, the width
and the time. Anything that came from a server goes through ``esc``."""

from collections.abc import Sequence
from datetime import datetime, tzinfo

from gpudrome.tui.model import Alert, Board, Gpu, Job, columns

# A narrower graph than this says nothing; a wider bar says no more.
MIN_GRAPH, MAX_BAR, MIN_BAR = 10, 36, 8
HISTORY_MAX_S, HISTORY_MIN_S = 3600.0, 300.0
GRAPH_ROWS = 3
CLASS_COLORS = ("error", "primary", "secondary", "success", "dim")


def esc(text: str) -> str:
    """Server text as literal markup. Textual's ``escape`` lets some of it through
    (a trailing backslash eats the closing tag; ``[ $x ]`` vanishes), so every
    ``[`` is escaped and backslashes become a look-alike."""
    return text.replace("\\", "\u29f5").replace("[", "\\[")


class When:
    """Times as the operator reads them, in one zone, against one "now"."""

    def __init__(self, now: float, zone: tzinfo | None = None) -> None:
        self.now, self.zone = now, zone

    def _at(self, ts: float) -> datetime:
        return datetime.fromtimestamp(ts, self.zone).astimezone(self.zone)

    def stamp(self) -> str:
        """With the zone: a box reached over SSH often runs on UTC."""
        at = self._at(self.now)
        return f"{at:%a} {at.day} {at:%b %H:%M %Z}"

    def clock(self, ts: float) -> str:
        """HH:MM, with the day when it is not today."""
        at = self._at(ts)
        today = at.date() == self._at(self.now).date()
        return at.strftime("%H:%M" if today else "%a %H:%M")

    def left(self, ts: float) -> str:
        minutes = max(0, round((ts - self.now) / 60))
        if minutes < 60:  # noqa: PLR2004 — an hour
            return f"{minutes} min"
        return f"{minutes // 60} h {minutes % 60:02d} min"


def badge(text: str, color: str) -> str:
    return f"[$background on ${color} b] {text} [/]"


def cls_tag(priority: int) -> str:
    color = CLASS_COLORS[priority] if 0 <= priority < len(CLASS_COLORS) else "dim"
    return badge(f"P{priority}", color)


def badges(job: Job) -> str:
    out = []
    if job.exclusive:
        out.append(badge("EXCLUSIVE", "warning"))
    if job.sealed:
        out.append(badge("SEALED", "error"))
    if job.counters_only:
        out.append(badge("COUNTERS ONLY", "secondary"))
    if job.state in ("yielding", "draining", "held"):
        out.append(badge(job.state.upper(), "warning"))
    return " ".join(out)


def bar(pct: int, width: int) -> str:
    full = round(width * pct / 100)
    return f"[$primary]{'█' * full}[/][$line]{'░' * (width - full)}[/]"


def eta(job: Job, when: When) -> str:
    if job.eta is None:
        return "unknown"
    return f"{when.clock(job.eta)} [$dim](in {when.left(job.eta)})[/]"


def rate(job: Job) -> str:
    parts = []
    if job.items_per_h is not None:
        parts.append(f"{job.items_per_h:,.0f} items/h")
    if job.tok_s is not None:
        parts.append(f"{job.tok_s:.0f} tok/s")
    return " · ".join(parts) or "[$dim]not measured yet[/]"


def counts(job: Job) -> str:
    done = f"{job.processed}/{job.total} items" if job.total else f"{job.processed} items"
    return done + (f" · [$error]{job.failed} failed[/]" if job.failed else "")


def bump_mark(job: Job, when: When) -> str:
    if job.bump is None:
        return ""
    cap = f" (cap {when.clock(job.bump.until)})" if job.bump.until is not None else ""
    return f"[$primary b]▲ bumped[/] [$dim]· until done{cap}[/]"


def note(job: Job) -> str:
    if job.state == "yielding":
        why = f": {esc(job.yield_reason)}" if job.yield_reason else ""
        return f"asked to yield between items{why}"
    if job.state == "draining":
        return "waiting for the slots to empty"
    return ""


def description(job: Job) -> str:
    if job.counters_only:
        return "[$dim]no description: counters only[/]"
    return esc(job.description) if job.description else "[$dim]no description[/]"


def _lines(*lines: str) -> str:
    return "\n".join(line for line in lines if line)


def now_row(job: Job, expanded: bool, width: int, when: When) -> str:
    """Variant A1: a list of the running jobs, the selected one expanded."""
    head = f"{cls_tag(job.priority)} [b]{esc(job.type)}[/]"
    why = f"[$warning]{note(job)}[/]" if note(job) else ""
    pct = "" if job.pct is None else f"{job.pct} %"
    if not expanded:
        short = "unknown" if job.eta is None else when.clock(job.eta)
        summary = f"▸ {head}  {pct or counts(job)}  [$dim]ETA[/] {short}"
        return _lines(summary, badges(job), bump_mark(job, when), why)
    wide = max(MIN_BAR, min(MAX_BAR, width - 13))
    return _lines(
        f"▾ {head}",
        badges(job),
        "" if job.pct is None else f"{bar(job.pct, wide)} {pct}",
        counts(job),
        f"[$dim]ETA[/] [b]{eta(job, when)}[/]",
        f"[$dim]rate[/] {rate(job)}",
        f"[$dim]owner[/] {esc(job.owner)}",
        description(job),
        bump_mark(job, when),
        why,
    )


def starts(job: Job, when: When) -> str:
    if job.planned:
        opens = job.next_opening(when.now)
        return "window" if opens is None else when.clock(opens)
    return "" if job.position is None else f"#{job.position}"


def ahead_row(job: Job, when: When) -> str:
    wait = esc((job.wait_reason or job.state).replace("-", " "))
    flags = "".join(
        f" [{color}]{label}[/]"
        for on, label, color in (
            (job.exclusive, "exclusive", "$warning"),
            (job.sealed, "sealed", "$error"),
            (job.counters_only, "counters only", "$secondary"),
            (job.state == "held", "held", "$warning"),
        )
        if on
    )
    return _lines(
        f"{cls_tag(job.priority)} [b]{esc(job.type)}[/]  [$primary]{starts(job, when)}[/]",
        f"[$dim]{esc(job.owner)} · {wait}[/]{flags}",
        f"[$dim]{esc('; '.join(w.label() for w in job.windows))}[/]" if job.planned else "",
        bump_mark(job, when),
    )


def job_detail(job: Job, when: When) -> str:
    rows = [("id", esc(job.id)), ("owner", esc(job.owner)), ("class", esc(job.cls))]
    rows.append(("state", esc(job.state)))
    rows.append(("done", counts(job)))
    if job.active:
        rows += [("rate", rate(job)), ("ETA", eta(job, when))]
    elif job.queued:
        rows.append(("waits", esc(job.wait_reason or "its turn")))
        if job.position is not None:
            rows.append(("place", str(job.position)))
        if job.windows:
            rows.append(("window", esc("; ".join(w.label() for w in job.windows))))
        rows.append(("ETA", eta(job, when)))
    if job.profile:
        rows.append(("model", esc(job.profile)))
    if job.slots is not None:
        rows.append(("slots", str(job.slots)))
    if job.ref:
        rows.append(("ref", esc(job.ref)))
    if job.bump is not None:
        if job.bump.by:
            rows.append(("by", esc(job.bump.by)))
        if job.bump.why:
            rows.append(("why", esc(job.bump.why)))
    table = "\n".join(f"[$dim]{name:<8}[/]{value}" for name, value in rows)
    return "\n\n".join(
        part
        for part in (
            _lines(f"[b]{esc(job.type)}[/]  {cls_tag(job.priority)}", badges(job)),
            description(job),
            table,
            _lines(bump_mark(job, when), f"[$warning]{note(job)}[/]" if note(job) else ""),
        )
        if part
    )


def requests_block(board: Board) -> str:
    if "traffic" in board.errors or board.traffic is None:
        why = board.errors.get("traffic", "not asked yet")
        return f"[b]REQUESTS[/]\n[$warning]unknown[/] [$dim]{esc(why)}[/]"
    live = board.traffic.live()
    if not live:
        return "[b]REQUESTS[/] [$dim]per class[/]\n[$dim]none live[/]"
    lines = ["[b]REQUESTS[/] [$dim]per class, jobs' own included[/]"]
    for c in live:
        tag = "" if c.priority is None else f"{cls_tag(c.priority)} "
        waiting = f" · [$warning]{c.waiting} waiting[/]" if c.waiting else ""
        slow = "" if c.wait_p95_s is None else f" · [$dim]p95 wait {c.wait_p95_s:.1f} s[/]"
        lines.append(f"{tag}{esc(c.name)}\n  [$success]● {c.active} live[/]{waiting}{slow}")
    return "\n".join(lines)


def top_bar(board: Board, server: str, prog: str, when: When, narrow: bool) -> str:
    if board.stale:
        dot = "[$error b]● not refreshing[/]"
    elif board.queue is None:
        dot = "[$dim]○[/]"
    else:
        dot = "[$success]●[/]"
    found = board.alerts(when.zone)
    if not found:
        alerts = "[$dim]no alerts[/]"
    else:
        color = "$error" if found[0].bad else "$warning"
        alerts = f"[{color} b]⚠ {len(found)} alert{'s' if len(found) > 1 else ''}[/]"
    running = board.queue.running() if board.queue else []
    if board.queue is None:
        current = "[$dim]…[/]"
    elif board.stale:
        current = "[$dim]current job unknown[/]"
    elif running:
        job = running[0]
        pct = "" if job.pct is None else f" {job.pct} %"
        more = f" [$dim]+{len(running) - 1}[/]" if len(running) > 1 else ""
        flag = " [$warning]yielding[/]" if job.state == "yielding" else ""
        current = f"[$success]▶[/] {esc(job.type)}{pct}{flag}{more}"
    elif board.traffic and board.traffic.active and "traffic" not in board.errors:
        current = "[$success]▶[/] requests only"
    else:
        current = "[$dim]■ no job running[/]"
    name = f"[$primary b]{esc(prog)}[/] {esc(server)} {dot}"
    if narrow:
        return f"{name}  {alerts}\n[$dim]{when.stamp()}[/]  {current}"
    return f"{name}   {when.stamp()}   {alerts}   {current}"


def alert_list(alerts: Sequence[Alert]) -> str:
    if not alerts:
        return "[$dim]Nothing needs attention.[/]"
    shown = []
    for alert in alerts:
        color, label = ("$error", "FAULT") if alert.bad else ("$warning", "WARNING")
        shown.append(f"[{color} b]{label}[/]\n{esc(alert.text)}")
    return "\n\n".join(shown)


def area(values: Sequence[float | None], low: float, high: float, height: int) -> list[str]:
    """A block area chart on a fixed scale. A column with no measurement is a dot
    on the baseline, so a gap never reads as zero."""
    eighths = [
        None if v is None else round(min(1.0, max(0.0, (v - low) / (high - low))) * height * 8)
        for v in values
    ]
    rows = []
    for row in range(height - 1, -1, -1):
        rows.append(
            "".join(
                ("·" if row == 0 else " ")
                if e is None
                else " ▁▂▃▄▅▆▇█"[max(0, min(8, e - 8 * row))]
                for e in eighths
            )
        )
    return rows


def device(board: Board, index: int, gpu: Gpu, width: int, when: When) -> str:
    """One GPU: load, temperature and power over time, and its memory now."""
    width = max(MIN_GRAPH, width)
    first = board.history[0].ts if board.history else when.now
    span = min(HISTORY_MAX_S, max(HISTORY_MIN_S, when.now - first))
    stale = "telemetry" in board.errors
    lines = [f"[$dim]{esc(gpu.name)}[/]"]
    if stale:
        lines.append("[$warning]not refreshing; last values[/]")
    measures = (
        ("LOAD", "%", "util", 0.0, 100.0, "primary"),
        ("TEMP", "°C", "temp", 30.0, 90.0, "warning"),
        ("POWER", "W", "power", 0.0, gpu.power_max or 350.0, "secondary"),
    )
    for name, unit, attr, low, high, color in measures:
        value = getattr(gpu, attr)
        shown = "n/a" if value is None else f"{value:.0f} {unit}"
        lines.append(
            f"\n[b]{name:<6}[/][${color} b]{shown}[/]  [$dim]scale {low:.0f}-{high:.0f}[/]"
        )
        values = columns(
            board.history, index, attr, when.now - span, when.now, width, board.history_step_s
        )
        lines += [f"[${color} on $panel]{row}[/]" for row in area(values, low, high, GRAPH_ROWS)]
    since = "" if board.server_history else ", since opened"
    lines.append(f"[$dim]last {span / 60:.0f} min → now{since}[/]")
    if gpu.mem_used_mib is not None and gpu.mem_total_mib:
        used, total = gpu.mem_used_mib / 1024, gpu.mem_total_mib / 1024
        pct = min(100, round(100 * used / total))
        lines.append(f"\n[b]VRAM[/]  {used:.1f} / {total:.0f} GB\n{bar(pct, width)}")
    else:
        lines.append("\n[b]VRAM[/]  [$dim]not reported[/]")
    return "\n".join(lines)
