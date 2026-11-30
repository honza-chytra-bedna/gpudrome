# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The board's parts below the screen: servers file, API adapter, client,
judgements and markup, and the ``top`` command."""

import json
import random
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.content import Content

from gpudrome import cli
from gpudrome.proxy import RequestProxy, create_proxy
from gpudrome.tui import config, render, wire
from gpudrome.tui.client import Api, ApiError
from gpudrome.tui.config import ConfigError, Server
from gpudrome.tui.model import Board, Gpu, Job, Queue, Sample, Traffic, columns
from tests.conftest import ADMIN_TOKEN, READ_TOKEN
from tests.test_joblane_support import Harness, harness
from tests.test_tui_fake import NOW, TOKEN_FILE, URL, ZONE, FakeServer, home, server

__all__ = ["harness", "home"]

SECRET = "admin-secret"  # noqa: S105 — the fake's token


def api_on(handler: Callable[[httpx.Request], httpx.Response]) -> Api:
    return Api(server(), SECRET, httpx.MockTransport(handler), lambda: NOW)


def fake_api(fake: FakeServer, token: str = SECRET) -> Api:
    return Api(server(), token, fake.transport, lambda: NOW)


# -- servers.toml and the token file ----------------------------------------------


def test_a_saved_server_reads_back_and_the_file_keeps_its_comments(tmp_path: Path) -> None:
    path = tmp_path / "gpudrome" / "servers.toml"
    config.save_server(Server("box", URL, TOKEN_FILE), path)
    path.write_text("# mine\n" + path.read_text())
    config.save_server(Server('second "one"', URL, "/t", "https://m.example:1"), path)
    got = config.load_servers(path)
    assert list(got) == ["box", 'second "one"']
    assert got['second "one"'].metrics_url == "https://m.example:1"
    assert path.read_text().startswith("# mine\n")
    assert SECRET not in path.read_text()
    with pytest.raises(ConfigError, match="already in"):
        config.save_server(Server("box", URL, "/other"), path)


@pytest.mark.parametrize(
    "table",
    [
        f'url = "{URL}"\ntoken = "{SECRET}"',
        f'url = "{URL}"\ntoken_file = "gdr_{SECRET}"',
        f'url = "https://me:{SECRET}@box:8443"\ntoken_file = "/t"',
    ],
)
def test_a_token_in_the_servers_file_is_refused_and_not_repeated(
    tmp_path: Path, table: str
) -> None:
    path = tmp_path / "servers.toml"
    path.write_text(f"[servers.box]\n{table}\n")
    with pytest.raises(ConfigError) as exc:
        config.load_servers(path)
    assert SECRET not in str(exc.value)


@pytest.mark.parametrize("content", [f"{SECRET}\nsecond-line", f"{SECRET} é", ""])
def test_a_bad_token_file_never_quotes_its_content(tmp_path: Path, content: str) -> None:
    path = tmp_path / "token"
    path.write_text(content)
    with pytest.raises(ConfigError) as exc:
        config.read_token(str(path))
    assert SECRET not in str(exc.value)


@pytest.mark.parametrize(
    ("url", "metrics", "expected"),
    [
        (URL, None, "https://gpu-box.example:10443"),
        ("http://192.0.2.1:8100", None, None),
        (URL, "https://other:9/", "https://other:9"),
    ],
)
def test_where_the_metrics_are(url: str, metrics: str | None, expected: str | None) -> None:
    assert Server("s", url, "/t", metrics).metrics_base == expected


# -- the adapter ------------------------------------------------------------------


def test_server_text_reaches_no_terminal_control_and_counters_only_keeps_none() -> None:
    raw = FakeServer().queue()
    raw["jobs"][0]["description"] = "hi\x1b]0;title\x07\nthere"
    raw["jobs"][1].update(description="a name", ref="repo#1")
    queue = wire.queue(raw)
    first = queue.jobs[0].description
    assert first is not None
    assert first.isprintable()
    assert (queue.jobs[1].description, queue.jobs[1].ref) == (None, None)


def test_the_servers_unknown_eta_wins_over_the_older_prediction() -> None:
    raw = FakeServer().queue()["jobs"][2]
    assert wire.job(raw, "parallel").eta is None
    del raw["eta"]
    assert wire.job(raw, "serial").eta == NOW + 9000


@pytest.mark.parametrize("body", [None, [], {"jobs": [{}]}, {"jobs": "x"}])
def test_an_unexpected_queue_is_an_error_not_an_empty_queue(body: Any) -> None:
    with pytest.raises(ValueError, match=r"job"):
        wire.queue(body)


def test_a_job_id_cannot_change_the_bump_path() -> None:
    assert wire.bump_path("../../pinned?x") == "/api/gpu/jobs/..%2F..%2Fpinned%3Fx/bump"


def test_an_absurd_number_is_unknown_not_a_crash() -> None:
    raw = FakeServer().queue()["jobs"][0]
    raw.update(eta=1e300, created_at=float("nan"))
    got = wire.job(raw, "parallel")
    assert (got.eta, got.created_at) == (None, 0.0)


# -- the live API's own answers ---------------------------------------------------


async def test_the_client_reads_the_real_manager_and_proxy(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fake could drift from the API; this reads what the code serves today."""
    harness.submit("extract", items_total=7)
    manager: Any = harness.client.app

    async def no_engine(_self: RequestProxy, _url: str) -> int:
        return 4

    monkeypatch.setattr(RequestProxy, "_probe_slots", no_engine)
    proxy = create_proxy(harness.settings)
    hosts = {8443: httpx.ASGITransport(manager), 10443: httpx.ASGITransport(proxy)}

    class Both(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return await hosts[request.url.port or 0].handle_async_request(request)

    api = Api(server(), READ_TOKEN, Both())
    found = await api.check()
    assert found.outcome == "connected", found.detail
    board = Board()
    await api.refresh(board)
    ids = [event async for event in api.events(0, follow=False)]
    await api.close()
    await proxy.aclose()
    assert board.errors == {}
    assert board.queue is not None
    [job] = board.queue.jobs
    assert (job.type, job.state, job.total, job.profile) == ("extract", "queued", 7, "beta")
    assert board.telemetry is not None
    assert board.traffic is not None
    assert {c.name for c in board.traffic.classes} >= {"interactive", "bulk"}
    assert ids


async def test_the_real_manager_refuses_an_unknown_token(harness: Harness) -> None:
    api = Api(server(), "wrong", httpx.ASGITransport(harness.client.app))
    assert (await api.check()).outcome == "wrong-scope"
    # And the real bump route does not exist yet, or answers an admin: either way
    # the client turns it into a sentence.
    admin = Api(server(), ADMIN_TOKEN, httpx.ASGITransport(harness.client.app))
    with pytest.raises(ApiError):
        await admin.bump("j-none", "")


# -- connect and feeds ------------------------------------------------------------


@pytest.mark.parametrize(
    ("token", "outcome", "admin"),
    [
        ("admin-secret", "connected", True),
        ("read-secret", "connected", False),
        ("jobs-secret", "connected", False),
        ("nope", "wrong-scope", False),
    ],
)
async def test_check(token: str, outcome: str, admin: bool) -> None:
    found = await fake_api(FakeServer(), token).check()
    assert (found.outcome, found.admin) == (outcome, admin)


async def test_a_server_without_whoami_connects_with_unknown_scopes() -> None:
    found = await fake_api(FakeServer(modern=False)).check()
    assert (found.outcome, found.scopes, found.admin) == ("connected", None, False)


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (httpx.Response(401, json={"detail": "bearer token required"}), "wrong-scope"),
        (httpx.Response(404), "unreachable"),
        (httpx.Response(502, text="bad gateway"), "unreachable"),
        (httpx.Response(200, text="<html>"), "unreachable"),
        (httpx.Response(200, json={"hello": 1}), "unreachable"),
    ],
)
async def test_check_against_something_else(answer: httpx.Response, outcome: str) -> None:
    assert (await api_on(lambda _r: answer).check()).outcome == outcome


async def test_a_tls_failure_names_the_certificate_rule() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[SSL: TLSV1_ALERT_INTERNAL_ERROR]", request=request)

    found = await api_on(fail).check()
    assert found.outcome == "unreachable"
    assert "certificate" in found.detail


async def test_a_redirect_is_not_followed_with_the_token() -> None:
    seen: list[str] = []

    def away(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://elsewhere.example/"})

    assert (await api_on(away).check()).outcome == "unreachable"
    assert "elsewhere.example" not in seen


async def test_a_failed_feed_keeps_the_last_answer_and_says_so() -> None:
    fake, board = FakeServer(), Board()
    api = fake_api(fake)
    await api.refresh(board)
    assert board.headline().startswith("parallel · 2 jobs")
    fake.down = {"/api/gpu/queue", "/dispatch/metrics"}
    await api.refresh(board)
    assert board.stale
    assert board.queue is not None
    assert len(board.queue.jobs) == 6
    alerts = board.alerts(ZONE)
    assert alerts[0].bad
    assert "data of 12:20:00" in alerts[0].text
    fake.down = set()
    await api.refresh(board)
    assert board.errors == {}


async def test_gpu_history_is_merged_from_where_it_stopped() -> None:
    fake, board = FakeServer(), Board()
    api = fake_api(fake)
    await api.refresh_gpu(board)
    count = len(board.history)
    await api.refresh_gpu(board)
    asked = [r.url.params.get("since") for r in fake.requests if "history" in r.url.path]
    assert asked == [None, str(NOW)]
    assert board.server_history
    assert len(board.history) == count == 361
    assert any(s.gpus is None for s in board.history)


async def test_without_a_history_endpoint_the_board_collects_its_own() -> None:
    fake, board = FakeServer(modern=False), Board()
    api = fake_api(fake)
    await api.refresh_gpu(board)
    await api.refresh_gpu(board)
    assert not board.server_history
    assert len(board.history) == 2
    assert sum("history" in r.url.path for r in fake.requests) == 1, "asked once"


async def test_events_survive_being_cut_anywhere() -> None:
    fake = FakeServer()
    fake.events = [3, 4, 15]
    opened: list[bool] = []
    api = fake_api(fake)
    got = [e.id async for e in api.events(3, follow=True, on_open=lambda: opened.append(True))]
    assert got == [4, 15]
    assert opened
    assert fake.requests[-1].url.params["follow"] == "true"


async def test_a_refusal_carries_the_servers_code() -> None:
    fake = FakeServer()
    fake.pinned = True
    with pytest.raises(ApiError, match=r"HTTP 423: box is pinned"):
        await fake_api(fake).bump("j-weekly", "why")


async def test_bump_and_unbump_follow_the_contract() -> None:
    fake = FakeServer()
    api = fake_api(fake)
    await api.bump("j-eval", "release-gate")
    await api.bump("j-weekly", "")
    await api.unbump("j-eval")
    assert fake.changes() == [
        ("POST", "/api/gpu/jobs/j-eval/bump", {"why": "release-gate"}),
        ("POST", "/api/gpu/jobs/j-weekly/bump", {}),
        ("DELETE", "/api/gpu/jobs/j-eval/bump", None),
    ]


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("bump", "j was bumped by op"),
        ("unbump", "the bump of j was undone by op"),
        ("bump-expired", "the bump of j reached its safety cap"),
        ("commit", None),
    ],
)
def test_which_events_are_announced(kind: str, said: str | None) -> None:
    found = wire.event({"id": 1, "event": kind, "job_id": "j", "actor": "op", "cap_s": None})
    assert found is not None
    assert found.announcement() == said


async def test_a_job_lane_refusal_carries_its_code() -> None:
    with pytest.raises(ApiError, match=r"HTTP 404: no-such-job"):
        await fake_api(FakeServer()).bump("j-none", "")


async def test_a_closed_client_answers_with_a_sentence() -> None:
    api, board = fake_api(FakeServer()), Board()
    await api.close()
    await api.refresh(board)
    assert board.errors["queue"] == "the connection is closed"
    with pytest.raises(ApiError, match="closed"):
        async for _ in api.events(0, follow=True):
            pass


# -- judgements -------------------------------------------------------------------


def a_job(job_id: str, priority: int = 4, state: str = "queued", **more: Any) -> Job:
    return Job(job_id, "o", job_id, state, "bulk", priority, **more)


def test_nothing_running_is_idle_only_when_the_requests_are_known_to_be_quiet() -> None:
    board = Board(queue=Queue(slots=4))
    assert board.headline() == "no jobs running · request traffic unknown"
    board.traffic = Traffic()
    assert board.headline() == "idle"
    board.errors["traffic"] = "down"
    assert "unknown" in board.headline()


async def test_requests_alone_are_not_idle() -> None:
    fake, board = FakeServer(), Board()
    fake.jobs = []
    await fake_api(fake).refresh(board)
    assert board.headline() == "busy · requests only · 3 of 4 slots"


async def test_the_waiting_jobs_follow_the_servers_position() -> None:
    fake = FakeServer()
    for entry, position in zip(fake.jobs[2:5], (3, 1, 2), strict=True):
        entry["position"] = position
    queue = wire.queue(fake.queue())
    assert [j.id for j in queue.next_up()] == ["j-eval", "j-reader", "j-weekly"]
    assert [j.id for j in queue.planned(NOW)] == ["j-night"]
    opens = queue.planned(NOW)[0].next_opening(NOW)
    assert render.When(NOW, ZONE).clock(opens or 0) == "23:15"


def test_without_positions_a_bump_goes_ahead_of_everything_below_interactive() -> None:
    bumped = a_job("bumped", 4, bump=wire._bump({"at": 5.0}))
    queue = Queue((a_job("p2", 2), bumped, a_job("p1", 1), a_job("held", 0, "held")))
    assert [j.id for j in queue.next_up()] == ["p1", "bumped", "p2", "held"]


@pytest.mark.parametrize(
    ("job", "word"),
    [
        (a_job("a", 1), "already come before"),
        (a_job("a", 3, bump=wire._bump({})), "already bumped"),
        (a_job("a", 3, "done"), "finished"),
        (a_job("a", 4), None),
    ],
)
def test_what_cannot_be_bumped(job: Job, word: str | None) -> None:
    refusal = job.bump_refusal()
    assert refusal is None if word is None else word in str(refusal)


def test_a_job_that_waits_for_its_profile_or_failed_raises_an_alert() -> None:
    queue = Queue((a_job("a", wait_reason="profile-not-loaded"), a_job("b", state="failed")))
    texts = [a.text for a in Board(queue=queue).alerts()]
    assert texts == ["Job b (b) failed.", "Job a waits: profile-not-loaded."]


# -- markup -----------------------------------------------------------------------


def test_server_text_is_shown_literally_whatever_it_looks_like() -> None:
    pieces = ["[", "]", "\\", "/", "$", "@", "=", "'", '"', " ", "a", "[/]", "[b]", "x=", "\n"]
    rng = random.Random(58)  # noqa: S311 — a repeatable fuzz
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 9)))
        shown = text.replace("\\", "\u29f5")
        content = Content.from_markup(f"[b]{render.esc(text)}[/] | {render.esc(text)}")
        assert content.plain == f"{shown} | {shown}", repr(text)
        assert len(content.spans) <= 1, repr(text)


def test_a_graph_keeps_its_scale_and_draws_a_gap_as_a_gap() -> None:
    assert render.area([50.0] * 4, 0, 100, 2) == ["    ", "████"]
    assert render.area([100.0, None, 0.0], 0, 100, 2) == ["█  ", "█· "]


def test_samples_land_in_time_not_in_list_order() -> None:
    gpu = (Gpu(util=80.0),)
    samples = [Sample(10.0, gpu), Sample(15.0, None), Sample(40.0, gpu)]
    got = columns(samples, 0, "util", 0.0, 40.0, 8, 5.0)
    assert got == [None, 80.0, None, None, None, None, None, 80.0]
    # More columns than samples leave no holes between neighbours.
    dense = [Sample(float(t), gpu) for t in range(5, 41, 5)]
    assert columns(dense, 0, "util", 0.0, 40.0, 80, 5.0) == [80.0] * 80


def test_old_data_is_marked_in_the_top_bar() -> None:
    board = Board(queue=Queue((replace(a_job("x", state="running"), total=10, ok=5),)))
    when = render.When(NOW, ZONE)
    assert "x 50 %" in render.top_bar(board, "box", "gdr", when, narrow=False)
    board.errors["queue"] = "gone"
    bar = render.top_bar(board, "box", "gdr", when, narrow=False)
    assert "not refreshing" in bar
    assert "50 %" not in bar


# -- the command ------------------------------------------------------------------


def check(*argv: str) -> int:
    return cli.main(["top", "--check", *argv])


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize(
    ("token", "code", "word"),
    [
        ("token", 0, "connected"),
        ("bad", 3, "wrong-scope"),
    ],
)
def test_check_is_scriptable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    token: str,
    code: int,
    word: str,
) -> None:
    real, fake = Api.open, FakeServer()
    monkeypatch.setattr(Api, "open", lambda s: real(s, fake.transport))
    config.save_server(Server("box", URL, f"~/.config/gpudrome/{token}"))
    assert check("--server", "box") == code
    out = capsys.readouterr().out
    assert out.startswith(f"{word}: {URL}")
    assert "secret" not in out
    # One saved server needs no name.
    assert check() == code


@pytest.mark.usefixtures("home")
def test_check_reports_an_unreachable_server() -> None:
    assert check("--url", "http://127.0.0.1:1", "--token-file", TOKEN_FILE) == 1


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--server", "nope"],
        ["--url", URL],
        ["--token-file", TOKEN_FILE],
        ["--url", URL, "--token-file", "~/nothing-here"],
        ["--url", URL, "--token-file", "gdr_" + "x" * 30],
    ],
)
def test_a_usage_error_exits_2_and_repeats_no_secret(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    assert check(*argv) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("gdr top: ")
    assert "xxxxxxxx" not in captured.err + captured.out


def isolated(code: str, home: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 — this interpreter, a literal program
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={"HOME": str(home)},
    )


def test_the_server_and_the_cli_never_import_textual(home: Path) -> None:
    done = isolated(
        "import sys, gpudrome.app, gpudrome.proxy, gpudrome.cli;"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'textual'))",
        home,
    )
    assert done.stdout.strip() == "[]", done.stderr


def test_without_textual_check_works_and_the_board_says_what_to_install(home: Path) -> None:
    program = (
        "import sys; sys.modules['textual'] = None;"
        "from gpudrome import cli; sys.exit(cli.main({argv}))"
    )
    argv = ["top", "--url", "http://127.0.0.1:1", "--token-file", TOKEN_FILE]
    board = isolated(program.format(argv=json.dumps(argv)), home)
    assert board.returncode == 2, board.stderr
    assert "'tui' extra" in board.stderr
    checked = isolated(program.format(argv=json.dumps([*argv, "--check"])), home)
    assert checked.returncode == 1, checked.stderr
