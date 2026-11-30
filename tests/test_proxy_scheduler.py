# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The request lane's pure parts: admission order, classification, config."""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from gpudrome.dispatch import ledger
from gpudrome.dispatch.config import ConfigFile, DispatchConfig, UnknownClassError
from gpudrome.dispatch.metrics import percentile
from gpudrome.dispatch.scheduler import Scheduler, Ticket

BATCH_TOKEN = "synthetic-batch-token"  # noqa: S105 — test fixture, not a credential


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Rig:
    """A scheduler plus the order in which it admitted things."""

    def __init__(self, slots: int = 1, **config: Any) -> None:
        self.config = DispatchConfig(**config)
        self.clock = Clock()
        self.sched = Scheduler(lambda: self.config, self.clock)
        self.sched.set_capacity(slots)
        self.order: list[str] = []
        self.tickets: dict[str, Ticket] = {}

    def submit(self, name: str, cls: str) -> Ticket:
        self.tickets[name] = self.sched.submit(
            cls, self.config.classes[cls], lambda: self.order.append(name)
        )
        return self.tickets[name]

    def finish(self, name: str) -> None:
        self.sched.finish(self.tickets[name])


def test_waiting_requests_are_admitted_by_priority_then_arrival() -> None:
    rig = Rig()
    rig.submit("running", "bulk")
    for name, cls in [
        ("bulk-1", "bulk"),
        ("adhoc", "adhoc"),
        ("sched", "scheduled"),
        ("bulk-2", "bulk"),
        ("chat", "interactive"),
        ("stt", "transcription"),
    ]:
        rig.submit(name, cls)
    assert rig.order == ["running"]
    for i in range(6):
        rig.finish(rig.order[i])
    assert rig.order[1:] == ["stt", "chat", "sched", "adhoc", "bulk-1", "bulk-2"]


def test_an_admitted_request_is_never_displaced_by_a_more_urgent_one() -> None:
    rig = Rig()
    bulk = rig.submit("bulk", "bulk")
    rig.submit("stt", "transcription")
    rig.clock.now += 100_000
    rig.sched.set_capacity(1)
    assert rig.order == ["bulk"]
    assert rig.sched.active("bulk") == 1
    assert bulk.admitted_at is not None


def test_a_p1_behind_a_full_p4_backlog_takes_the_next_free_slot() -> None:
    rig = Rig(slots=2, reserved_interactive_slots=0)
    for i in range(50):
        rig.submit(f"bulk-{i}", "bulk")
    # Old enough to be fully aged, and still behind interactive.
    rig.clock.now += 500
    rig.submit("chat", "interactive")
    rig.finish("bulk-0")
    assert rig.order[-1] == "chat"


def test_aging_lets_old_bulk_pass_newer_scheduled_work() -> None:
    rig = Rig(aging_step_s=60)
    rig.submit("running", "bulk")
    rig.submit("old-bulk", "bulk")
    rig.clock.now += 121  # two steps: P4 -> P2
    rig.submit("new-sched", "scheduled")
    rig.finish("running")
    assert rig.order[-1] == "old-bulk"


def test_before_it_has_aged_bulk_waits_behind_newer_scheduled_work() -> None:
    rig = Rig(aging_step_s=60)
    rig.submit("running", "bulk")
    rig.submit("old-bulk", "bulk")
    rig.clock.now += 59
    rig.submit("new-sched", "scheduled")
    rig.finish("running")
    assert rig.order[-1] == "new-sched"


def test_aging_never_reaches_the_interactive_tier() -> None:
    rig = Rig(aging_step_s=1, starve_after_s=10_000)
    rig.submit("running", "bulk")
    rig.submit("ancient-bulk", "bulk")
    rig.clock.now += 5_000
    rig.submit("chat", "interactive")
    rig.finish("running")
    assert rig.order[-1] == "chat"


def _stream_of_chat(rig: Rig, rounds: int, step_s: float) -> None:
    """One slot, never short of interactive work."""
    rig.submit("chat-0", "interactive")
    rig.submit("bulk", "bulk")
    for i in range(1, rounds + 1):
        rig.submit(f"chat-{i}", "interactive")
        rig.clock.now += step_s
        rig.finish(rig.order[-1])


def test_a_continuous_interactive_stream_cannot_starve_bulk() -> None:
    rig = Rig(starve_after_s=100)
    _stream_of_chat(rig, rounds=15, step_s=10)
    # Admitted at the first slot to free once it had waited 100 s: the tenth.
    assert rig.order.index("bulk") == 10


def test_the_starvation_rescue_is_one_per_interval_not_a_flood() -> None:
    rig = Rig(starve_after_s=100)
    rig.submit("chat-0", "interactive")
    for i in range(5):
        rig.submit(f"bulk-{i}", "bulk")
    for i in range(1, 26):
        rig.submit(f"chat-{i}", "interactive")
        rig.clock.now += 10
        rig.finish(rig.order[-1])
    admitted = [i for i, name in enumerate(rig.order) if name.startswith("bulk")]
    assert admitted == [10, 20]


def test_transcription_is_not_overtaken_by_a_starving_request() -> None:
    rig = Rig(starve_after_s=100)
    rig.submit("running", "interactive")
    rig.submit("bulk", "bulk")
    rig.clock.now += 1_000
    rig.submit("stt", "transcription")
    rig.finish("running")
    assert rig.order[-1] == "stt"


def test_one_slot_stays_free_for_interactive_classes() -> None:
    rig = Rig(slots=4)
    for i in range(6):
        rig.submit(f"bulk-{i}", "bulk")
    assert len(rig.order) == 3
    rig.submit("chat", "interactive")
    assert rig.order[-1] == "chat"


def test_starving_bulk_cannot_take_the_reserved_slot() -> None:
    rig = Rig(slots=2, starve_after_s=1)
    rig.submit("chat-0", "interactive")
    rig.submit("bulk-0", "bulk")
    rig.submit("bulk-1", "bulk")
    rig.submit("chat-1", "interactive")
    rig.clock.now += 10_000
    # The slot that frees is the reserved one: the shared one is still busy.
    rig.finish("chat-0")
    assert rig.order == ["chat-0", "bulk-0", "chat-1"]


def test_interactive_work_in_a_slot_does_not_shrink_the_shared_ones() -> None:
    rig = Rig(slots=3)
    rig.submit("chat", "interactive")
    rig.submit("bulk-0", "bulk")
    rig.submit("bulk-1", "bulk")
    assert rig.order == ["chat", "bulk-0", "bulk-1"]


def test_a_single_slot_server_reserves_nothing() -> None:
    rig = Rig(slots=1, reserved_interactive_slots=1)
    rig.submit("bulk", "bulk")
    assert rig.order == ["bulk"]
    assert rig.sched.reserved() == 0


def test_leaving_the_queue_frees_no_slot_and_finishing_twice_is_harmless() -> None:
    rig = Rig()
    rig.submit("running", "bulk")
    rig.submit("leaver", "bulk")
    rig.submit("next", "bulk")
    rig.finish("leaver")
    assert rig.order == ["running"]
    assert rig.sched.depth("bulk") == 1
    rig.finish("running")
    rig.finish("running")
    rig.finish("leaver")
    assert rig.order == ["running", "next"]
    assert rig.sched.active() == 1


def test_more_slots_admit_waiting_requests_at_once() -> None:
    rig = Rig()
    for i in range(4):
        rig.submit(f"chat-{i}", "interactive")
    rig.sched.set_capacity(3)
    assert rig.order == ["chat-0", "chat-1", "chat-2"]


def test_wait_is_measured_from_submission_to_admission() -> None:
    rig = Rig()
    rig.submit("running", "bulk")
    waiting = rig.submit("waiting", "bulk")
    rig.clock.now += 7
    rig.finish("running")
    assert waiting.wait_s == 7


def test_percentiles_are_nearest_rank_and_absent_without_data() -> None:
    values = [float(n) for n in range(1, 101)]
    assert percentile(values, 0.50) == 50
    assert percentile(values, 0.95) == 95
    assert percentile([3.0], 0.95) == 3
    assert percentile([], 0.5) is None


# -- classification and config ------------------------------------------------


def _with_batch_token(cls: str = "scheduled") -> DispatchConfig:
    return DispatchConfig(tokens={hashlib.sha256(BATCH_TOKEN.encode()).hexdigest(): cls})


@pytest.mark.parametrize("token", [None, "unmapped"], ids=["no-token", "unknown-token"])
@pytest.mark.parametrize(
    "claimed",
    [None, "transcription", "interactive", "scheduled", "adhoc", "bulk", "chat-moderation"],
)
def test_an_unmapped_caller_always_runs_as_bulk(token: str | None, claimed: str | None) -> None:
    """Unmapped callers are capped at P4, whatever they send."""
    assert DispatchConfig().classify(claimed, token) == "bulk"


def test_a_mapped_token_implies_its_class() -> None:
    assert _with_batch_token().classify(None, BATCH_TOKEN) == "scheduled"


def test_a_mapped_token_may_demote_itself_but_never_promote() -> None:
    config = _with_batch_token()
    assert config.classify("adhoc", BATCH_TOKEN) == "adhoc"
    assert config.classify("bulk", BATCH_TOKEN) == "bulk"
    assert config.classify("interactive", BATCH_TOKEN) == "scheduled"
    assert config.classify("transcription", BATCH_TOKEN) == "scheduled"


def test_a_token_mapped_to_an_interactive_class_gets_it() -> None:
    config = _with_batch_token("transcription")
    assert config.classify("transcription", BATCH_TOKEN) == "transcription"
    assert config.classify("interactive", BATCH_TOKEN) == "interactive"


def test_a_mapped_token_naming_an_unconfigured_class_is_refused() -> None:
    with pytest.raises(UnknownClassError):
        _with_batch_token().classify("blk", BATCH_TOKEN)


@pytest.mark.parametrize(
    "bad",
    [
        {"classes": {}},
        {"classes": {"x": -1, "bulk": 4}},
        {"unmapped_class": "nope"},
        {"tokens": {"abc": "nope"}},
        {"surprise": 1},
        # The cap is the least urgent class; anything above it undoes the rule.
        {"unmapped_class": "adhoc"},
        # ... and it is never an interactive one.
        {"classes": {"chat": 1}, "unmapped_class": "chat"},
    ],
)
def test_inconsistent_config_is_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DispatchConfig(**bad)


def test_config_edits_apply_without_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "dispatch.json"
    source = ConfigFile(path)
    assert source.current().starve_after_s == 600
    path.write_text(json.dumps({"starve_after_s": 30}))
    assert source.current().starve_after_s == 30
    path.unlink()
    assert source.current().starve_after_s == 600


def test_a_broken_edit_keeps_the_last_good_config(tmp_path: Path) -> None:
    path = tmp_path / "dispatch.json"
    path.write_text(json.dumps({"starve_after_s": 30}))
    source = ConfigFile(path)
    path.write_text('{"starve_after_s": 3')
    assert source.current().starve_after_s == 30


def test_a_broken_config_at_start_fails_loud(tmp_path: Path) -> None:
    path = tmp_path / "dispatch.json"
    path.write_text('{"unmapped_class": "nope"}')
    with pytest.raises(ValidationError):
        ConfigFile(path)


# -- ledger -------------------------------------------------------------------


@pytest.mark.parametrize("statement", ["UPDATE admissions SET class='x'", "DELETE FROM admissions"])
def test_the_ledger_is_append_only(tmp_path: Path, statement: str) -> None:
    db = tmp_path / "dispatch.db"
    ledger.record_admission(db, ledger.Admission("bulk", 4, 12, 1, 4))
    with sqlite3.connect(db) as conn, pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(statement)
    assert [r["class"] for r in ledger.tail(db)] == ["bulk"]
