# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Engine seam + reconciler units (fake docker, no I/O)."""

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from gpudrome import engine, reconcile
from gpudrome.profiles import ProfileInfo, args_to_argv, parse_args, serving_port
from gpudrome.services import ServiceInfo
from tests.conftest import FakeDocker

IMAGE = "example/llama:test"


def _responder(resp: httpx.Response) -> Callable[..., httpx.Response]:
    def _get(*_a: object, **_kw: object) -> httpx.Response:
        return resp

    return _get


def prof(name: str, text: str, issues: list[str] | None = None) -> ProfileInfo:
    args = parse_args(text)
    return ProfileInfo(name=name, args=args, model_refs=[], issues=issues or [])


def cat(
    profiles: list[ProfileInfo], services: list[ServiceInfo] | None = None
) -> dict[str, reconcile.Entry]:
    return reconcile.catalog(profiles, services or [], "/models", IMAGE)


def running(
    spec: engine.ServiceSpec, sha: str | None = None, state: str = "running"
) -> engine.Instance:
    return engine.Instance(
        name=spec.name,
        container_id="c0",
        state=state,
        status="Up",
        spec_sha=sha if sha is not None else spec.sha(),
        port=spec.port,
        health_path=spec.health_path,
    )


def spec_of(profile: ProfileInfo) -> engine.ServiceSpec:
    return profile.to_spec("/models", IMAGE)


# --- argv / identity ---------------------------------------------------------


def test_args_to_argv_preserves_order_and_bare_flags() -> None:
    args = parse_args("-m /models/a.gguf\n--flash-attn on\n--cont-batching\n--port 8081\n")
    assert args_to_argv(args) == [
        "-m",
        "/models/a.gguf",
        "--flash-attn",
        "on",
        "--cont-batching",
        "--port",
        "8081",
    ]


def test_spec_sha_tracks_every_field() -> None:
    base = engine.ServiceSpec(name="x", image=IMAGE, argv=("-m", "a"))
    assert base.sha() == engine.ServiceSpec(name="x", image=IMAGE, argv=("-m", "a")).sha()
    assert engine.ServiceSpec(name="x", image=IMAGE, argv=("-m", "b")).sha() != base.sha()
    assert engine.ServiceSpec(name="x", image="other", argv=("-m", "a")).sha() != base.sha()
    assert (
        engine.ServiceSpec(name="x", image=IMAGE, argv=("-m", "a"), gpu=False).sha() != base.sha()
    )


def test_serving_port_default_and_pinned() -> None:
    assert serving_port(parse_args("-m x\n")) == 8080
    assert serving_port(parse_args("--port 8081\n")) == 8081


def test_profile_compiles_to_spec() -> None:
    spec = spec_of(prof("alpha", "-m /models/a.gguf\n--port 8081\n"))
    assert spec.image == IMAGE
    assert spec.port == 8081
    assert spec.health_path == "/health"
    assert spec.volumes == ("/models:/models:ro",)
    assert spec.gpu is True


# --- docker round-trip through the fake --------------------------------------


@pytest.mark.usefixtures("fake_docker")
def test_start_ps_stop_roundtrip() -> None:
    spec = engine.ServiceSpec(
        name="stt",
        image="example/stt",
        port=9200,
        health_path=None,
        env=(("MODEL", "large-v3"),),
        env_file="/data/services/stt/env",
    )
    cid = engine.start(spec)
    assert cid.startswith("fake")
    (inst,) = engine.ps()
    assert inst.name == "stt"
    assert inst.state == "running"
    assert inst.port == 9200
    assert inst.health_path is None  # empty label -> no probe
    assert inst.spec_sha == spec.sha()
    engine.stop("stt")
    assert engine.ps() == []


def test_start_passes_env_volumes_and_gpu(fake_docker: FakeDocker) -> None:
    spec = engine.ServiceSpec(
        name="stt",
        image="example/stt",
        port=9200,
        volumes=("/data/x:/cache",),
        env=(("A", "1"),),
        env_file="/data/env",
        gpu=False,
    )
    engine.start(spec)
    (run_call,) = [c for c in fake_docker.calls if c[1] == "run"]
    assert "--gpus" not in run_call
    for expected in (["-v", "/data/x:/cache"], ["-e", "A=1"], ["--env-file", "/data/env"]):
        idx = run_call.index(expected[0])
        assert run_call[idx : idx + 2] == expected


@pytest.mark.usefixtures("fake_docker")
def test_stop_unknown_raises() -> None:
    with pytest.raises(engine.EngineError):
        engine.stop("ghost")


# --- catalog -----------------------------------------------------------------


def test_catalog_merges_and_flags_collisions() -> None:
    alpha = prof("alpha", "-m a\n")
    svc = ServiceInfo(
        name="stt", spec=engine.ServiceSpec(name="stt", image="x", port=9200), issues=[]
    )
    clash = ServiceInfo(
        name="alpha", spec=engine.ServiceSpec(name="alpha", image="x", port=9300), issues=[]
    )
    merged = reconcile.catalog([alpha], [svc, clash], "/models", IMAGE)
    assert merged["alpha"].kind == "service"  # collision entry wins with an issue
    assert "collides" in merged["alpha"].issues[-1]
    assert merged["stt"].kind == "service"
    assert merged["stt"].spec is not None


# --- plan (pure) -------------------------------------------------------------


def test_plan_starts_missing() -> None:
    alpha = prof("alpha", "-m a\n")
    p = reconcile.plan(["alpha"], cat([alpha]), [])
    assert p.start == ["alpha"]
    assert not p.destructive
    assert not p.empty


def test_plan_converged_is_empty() -> None:
    alpha = prof("alpha", "-m a\n")
    p = reconcile.plan(["alpha"], cat([alpha]), [running(spec_of(alpha))])
    assert p.empty


def test_plan_restarts_stale_sha_and_exited() -> None:
    alpha = prof("alpha", "-m a\n--port 8080\n")
    beta = prof("beta", "-m a\n--port 8081\n")
    stale = running(spec_of(alpha), sha="0" * 16)
    exited = running(spec_of(beta), state="exited")
    p = reconcile.plan(["alpha", "beta"], cat([alpha, beta]), [stale, exited])
    assert sorted(p.restart) == ["alpha", "beta"]
    assert p.destructive


def test_plan_stops_unwanted() -> None:
    alpha = prof("alpha", "-m a\n")
    p = reconcile.plan([], cat([alpha]), [running(spec_of(alpha))])
    assert p.stop == ["alpha"]
    assert p.destructive


def test_plan_blocks_unknown_broken_and_port_clash() -> None:
    alpha = prof("alpha", "-m a\n--port 8080\n")
    clash = prof("clash", "-m a\n--port 8080\n")
    broken = prof("broken", "-m missing\n", issues=["model not in registry: missing"])
    p = reconcile.plan(["alpha", "clash", "broken", "ghost"], cat([alpha, clash, broken]), [])
    assert p.start == ["alpha"]
    reasons = {b["profile"]: b["reason"] for b in p.blocked}
    assert reasons["ghost"] == "unknown profile/service"
    assert "registry" in reasons["broken"]
    assert "8080" in reasons["clash"]


def test_plan_covers_services_too() -> None:
    svc = ServiceInfo(
        name="stt", spec=engine.ServiceSpec(name="stt", image="x", port=9200), issues=[]
    )
    p = reconcile.plan(["stt"], cat([], [svc]), [])
    assert p.start == ["stt"]
    # a stale service instance restarts like any profile
    p2 = reconcile.plan(["stt"], cat([], [svc]), [running(svc.spec, sha="f" * 16)])  # type: ignore[arg-type]
    assert p2.restart == ["stt"]


def test_plan_signature_binds_actions() -> None:
    alpha = prof("alpha", "-m a\n")
    p1 = reconcile.plan(["alpha"], cat([alpha]), [])
    p2 = reconcile.plan([], cat([alpha]), [running(spec_of(alpha))])
    assert p1.signature() != p2.signature()


# --- apply -------------------------------------------------------------------


def test_apply_stops_before_starts_and_survives_errors(fake_docker: FakeDocker) -> None:
    alpha = prof("alpha", "-m /models/a.gguf\n--port 8080\n")
    beta = prof("beta", "-m /models/a.gguf\n--port 8081\n")
    engine.start(spec_of(beta))
    before = len(fake_docker.calls)
    the_plan = reconcile.Plan(start=["alpha"], stop=["beta", "ghost"])
    report = reconcile.apply(the_plan, cat([alpha, beta]))
    outcomes = {(r["action"], r["profile"]): r["outcome"] for r in report}
    assert outcomes[("stop", "beta")] == "ok"
    assert outcomes[("stop", "ghost")].startswith("error")  # did not abort the rest
    assert outcomes[("start", "alpha")] == "ok"
    # stops precede starts in the call log
    kinds = [c[1] for c in fake_docker.calls[before:] if c[1] in ("rm", "run")]
    assert kinds == ["rm", "rm", "run"]
    assert "lm-alpha" in fake_docker.containers
    assert "lm-beta" not in fake_docker.containers


# --- image identity: the same-tag rebuild the spec sha cannot see -------


def test_start_records_the_image_and_its_resolved_id(fake_docker: FakeDocker) -> None:
    spec = engine.ServiceSpec(name="alpha", image=IMAGE, port=8080)
    engine.start(spec)
    inst = next(i for i in engine.ps() if i.name == "alpha")
    assert inst.image == IMAGE
    assert inst.image_id == fake_docker.image_id_of(IMAGE)


def test_plan_restarts_when_the_image_moved_under_an_unchanged_tag(
    fake_docker: FakeDocker,
) -> None:
    """The same-tag rebuild, end to end.

    Nothing about the desired state changes: same profile, same argv, same tag,
    so the spec sha is byte-identical. Only the content behind the tag moved —
    which is what `docker build -t same:tag` and a re-pull both do.
    """
    alpha = prof("alpha", "-m a\n")
    engine.start(spec_of(alpha))
    inst = next(i for i in engine.ps() if i.name == "alpha")

    before = {IMAGE: fake_docker.image_id_of(IMAGE)}
    assert reconcile.plan(["alpha"], cat([alpha]), [inst], before).empty

    fake_docker.rebuild(IMAGE)
    after = {IMAGE: fake_docker.image_id_of(IMAGE)}
    assert after[IMAGE] != before[IMAGE]

    p = reconcile.plan(["alpha"], cat([alpha]), [inst], after)
    assert p.restart == ["alpha"], "a rebuilt image behind the same tag must be drift"
    assert p.destructive

    # And the spec sha genuinely did NOT change — i.e. the old comparison alone
    # would still report converged. Without this assertion the test could pass
    # for the wrong reason and we would not know.
    assert inst.spec_sha == spec_of(alpha).sha()


def test_plan_without_image_ids_is_unchanged_behaviour() -> None:
    """Callers that pass no mapping get the previous semantics, not a restart."""
    alpha = prof("alpha", "-m a\n")
    inst = running(spec_of(alpha))
    inst.image_id = "sha256:whatever"
    assert reconcile.plan(["alpha"], cat([alpha]), [inst]).empty


def test_unknown_image_id_does_not_read_as_changed() -> None:
    """A container started before the label existed must not restart-storm."""
    alpha = prof("alpha", "-m a\n")
    inst = running(spec_of(alpha))  # image_id is None, as pre-upgrade containers are
    p = reconcile.plan(["alpha"], cat([alpha]), [inst], {IMAGE: "sha256:brand-new"})
    assert p.empty


# --- engine build reporting: ask the process, not the config ----------


def test_engine_build_reads_build_info_from_props(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(url: str, **_kw: object) -> httpx.Response:
        assert url.endswith("/props")
        return httpx.Response(200, json={"build_info": "b10088-67b9b0e7f", "total_slots": 10})

    monkeypatch.setattr(httpx, "get", fake_get)
    assert engine.engine_build(8080) == "b10088-67b9b0e7f"


def test_engine_build_is_none_for_engines_without_props(monkeypatch: pytest.MonkeyPatch) -> None:
    """whisperx answers /health but has no /props — that is not an error."""
    monkeypatch.setattr(httpx, "get", _responder(httpx.Response(404)))
    assert engine.engine_build(9200) is None


def test_engine_build_survives_a_non_json_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "get", _responder(httpx.Response(200, text="hello")))
    assert engine.engine_build(9200) is None


def test_engine_build_is_none_when_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_kw: object) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", boom)
    assert engine.engine_build(8080) is None
    assert engine.engine_build(None) is None


# --- engine declaration: the repo decides, and floating tags are loud ---


def test_engine_image_is_declarable_in_desired_state(tmp_path: Path) -> None:
    f = tmp_path / "desired-state.yaml"
    f.write_text("engine:\n  image: ghcr.io/ggml-org/llama.cpp:server-cuda-b10331\ninstances: []\n")
    assert reconcile.load_engine_image(f) == "ghcr.io/ggml-org/llama.cpp:server-cuda-b10331"


def test_engine_image_absent_means_fall_back_to_settings(tmp_path: Path) -> None:
    """A box that declares nothing must behave exactly as it did before."""
    f = tmp_path / "desired-state.yaml"
    f.write_text("instances:\n  - profile: alpha\n")
    assert reconcile.load_engine_image(f) is None
    assert reconcile.load_engine_image(tmp_path / "nope.yaml") is None


def test_floating_tag_warns_pinned_build_does_not() -> None:
    assert reconcile.floating_tag_warning("ghcr.io/ggml-org/llama.cpp:server-cuda-b10331") is None
    warning = reconcile.floating_tag_warning("ghcr.io/ggml-org/llama.cpp:server-cuda")
    assert warning is not None
    assert "names no specific build" in warning
    # ':latest' and a bare image are the same hazard wearing different clothes.
    assert reconcile.floating_tag_warning("local-stt:latest") is not None
    assert reconcile.floating_tag_warning("someimage") is not None
