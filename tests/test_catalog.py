# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""Catalog provenance + sync.

The bug these guard against (2026-07-27): the box's gpudrome-config checkout sat
3 commits behind origin with two untracked files shadowing tracked paths, and
``/api/drift`` reported ``empty: true``. The plan was correct; the reference it
was computed against was not, and nothing in the response said so.
"""

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gpudrome import catalog
from gpudrome.app import create_app
from gpudrome.settings import Settings
from tests.conftest import OPERATE_TOKEN, READ_TOKEN, FakeDocker, auth


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 — fixed argv, test-local paths
        ["git", "-C", str(cwd), *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def catalog_repo(tmp_path: Path) -> tuple[Path, Path]:
    """An ``origin`` plus a clone of it — the box's replica relationship."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "--initial-branch=main", "--quiet")
    _git(origin, "config", "user.email", "test@example.invalid")
    _git(origin, "config", "user.name", "test")
    (origin / "ml-server").mkdir()
    (origin / "ml-server" / "demo.args").write_text("-m /models/a.gguf\n--port 8080\n")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-m", "seed", "--quiet")

    clone = tmp_path / "clone"
    subprocess.run(  # noqa: S603 — fixed argv, test-local paths
        ["git", "clone", "--quiet", str(origin), str(clone)],  # noqa: S607
        check=True,
        capture_output=True,
    )
    _git(clone, "config", "user.email", "test@example.invalid")
    _git(clone, "config", "user.name", "test")
    return origin, clone


def test_clean_checkout_is_not_stale(catalog_repo: tuple[Path, Path]) -> None:
    _, clone = catalog_repo
    prov = catalog.provenance(clone)
    assert prov["present"] is True
    assert prov["stale"] is False
    assert prov["dirty"] is False
    assert prov["behind"] == 0
    assert prov["branch"] == "main"
    assert prov["upstream"] == "origin/main"
    assert prov["rev"]


def test_behind_origin_is_stale(catalog_repo: tuple[Path, Path]) -> None:
    origin, clone = catalog_repo
    (origin / "ml-server" / "demo.args").write_text("-m /models/a.gguf\n--n-predict 2048\n")
    _git(origin, "commit", "-am", "cap generation", "--quiet")
    # A fetch updates the remote-tracking ref without changing the worktree —
    # exactly what the fetch-only timer does.
    _git(clone, "fetch", "--quiet", "origin")

    prov = catalog.provenance(clone)
    assert prov["behind"] == 1
    assert prov["stale"] is True
    assert prov["dirty"] is False  # behind is not the same failure as edited
    assert "behind" in (prov["reason"] or "")
    assert prov["fetched_at"]


def test_untracked_file_shadowing_a_tracked_path_is_dirty(
    catalog_repo: tuple[Path, Path],
) -> None:
    """The box's actual shape on 2026-07-27, reproduced end to end.

    A profile was added upstream *after* the box's HEAD, and someone dropped a
    copy into the worktree by hand. So it is untracked at HEAD, exists in
    origin/main, never updates on its own, and would make ``git pull`` refuse
    with "untracked working tree file would be overwritten".
    """
    origin, clone = catalog_repo
    (origin / "ml-server" / "czech-gemma-12b.args").write_text("-m /models/g.gguf\n")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-m", "add the demo profile", "--quiet")
    _git(clone, "fetch", "--quiet", "origin")
    # Hand-placed copy, never committed here — exactly what was on the box.
    (clone / "ml-server" / "czech-gemma-12b.args").write_text("-m /models/g.gguf\n")

    prov = catalog.provenance(clone)
    assert prov["dirty"] is True
    assert prov["stale"] is True
    assert any("czech-gemma-12b.args" in p and "shadows" in p for p in prov["dirty_paths"])
    # And a plain pull would indeed refuse, which is why sync must hard-reset.
    pull = subprocess.run(  # noqa: S603 — fixed argv, test-local paths
        ["git", "-C", str(clone), "pull", "--ff-only"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    assert pull.returncode != 0
    assert "would be overwritten" in (pull.stderr + pull.stdout)


def test_every_modified_file_is_reported_not_just_the_first(
    catalog_repo: tuple[Path, Path],
) -> None:
    """Regression: porcelain v1 leads unstaged edits with a space, so stripping
    the output mangled line 1 and dropped every subsequent modified file. Two
    hand-edited profiles must both surface — under-reporting dirt here reads as
    a clean reference, which is the whole bug this module exists to prevent."""
    _, clone = catalog_repo
    (clone / "ml-server" / "second.args").write_text("-m /models/b.gguf\n")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-m", "second profile", "--quiet")
    (clone / "ml-server" / "demo.args").write_text("hand-edited one\n")
    (clone / "ml-server" / "second.args").write_text("hand-edited two\n")

    prov = catalog.provenance(clone)
    assert len(prov["dirty_paths"]) == 2, prov["dirty_paths"]
    assert any("demo.args" in p for p in prov["dirty_paths"])
    assert any("second.args" in p for p in prov["dirty_paths"])


def test_box_local_file_is_not_dirty(catalog_repo: tuple[Path, Path]) -> None:
    """A file with no upstream counterpart does not corrupt the reference.

    Flagging it would make the warning noisy enough to ignore — which is how
    the original bug survived in plain sight.
    """
    _, clone = catalog_repo
    (clone / "ml-server" / "box-only.args").write_text("-m /models/local.gguf\n")
    prov = catalog.provenance(clone)
    assert prov["dirty"] is False
    assert prov["stale"] is False


def test_modified_tracked_file_is_dirty(catalog_repo: tuple[Path, Path]) -> None:
    _, clone = catalog_repo
    (clone / "ml-server" / "demo.args").write_text("-m /models/hand-edited.gguf\n")
    prov = catalog.provenance(clone)
    assert prov["dirty"] is True
    assert any("demo.args" in p for p in prov["dirty_paths"])


def test_missing_or_non_git_catalog_is_stale_but_not_dirty(tmp_path: Path) -> None:
    """Unversioned is loudly stale, but must not trip converge's dirty refusal:
    "git was never set up here" is a deployment state, not an unreviewed edit."""
    plain = tmp_path / "plain"
    plain.mkdir()
    for path in (plain, tmp_path / "does-not-exist"):
        prov = catalog.provenance(path)
        assert prov["present"] is False
        assert prov["stale"] is True
        assert prov["dirty"] is False


def test_sync_fast_forwards_and_discards_local_edits(catalog_repo: tuple[Path, Path]) -> None:
    origin, clone = catalog_repo
    (origin / "ml-server" / "demo.args").write_text("-m /models/a.gguf\n--n-predict 2048\n")
    _git(origin, "commit", "-am", "cap generation", "--quiet")
    (clone / "ml-server" / "demo.args").write_text("hand-edited on the box\n")
    (clone / "ml-server" / "box-only.args").write_text("keep me\n")

    result = catalog.sync(clone)

    assert result["synced"] is True
    assert result["changed"] is True
    assert result["before"]["dirty"] is True
    assert result["after"]["dirty"] is False
    assert result["after"]["behind"] == 0
    assert "--n-predict 2048" in (clone / "ml-server" / "demo.args").read_text()
    # Box-local files survive: reset does not touch untracked paths.
    assert (clone / "ml-server" / "box-only.args").is_file()


def test_sync_on_non_git_catalog_raises(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(catalog.CatalogError):
        catalog.sync(plain)


# --- API surface -------------------------------------------------------------


@pytest.fixture
def git_serving_setup(serving_setup: Settings, catalog_repo: tuple[Path, Path]) -> Settings:
    """The standard serving fixture, with its catalog made a real git clone."""
    _, clone = catalog_repo
    configs = serving_setup.configs_dir
    # Move the clone's .git into the configs dir so the existing profile/desired
    # fixtures stay exactly as the other serving tests build them.
    (configs / ".git").symlink_to(clone / ".git")
    return serving_setup


@pytest.mark.usefixtures("fake_docker")
def test_drift_and_status_carry_catalog_provenance(serving_setup: Settings) -> None:
    client = TestClient(create_app(serving_setup))
    for path in ("/api/drift", "/api/status"):
        body = client.get(path, headers=auth(READ_TOKEN)).json()
        assert "catalog" in body, path
        assert set(body["catalog"]) >= {
            "rev",
            "branch",
            "dirty",
            "behind",
            "fetched_at",
            "stale",
        }


@pytest.mark.usefixtures("fake_docker")
def test_drift_does_no_network_io(serving_setup: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """A staleness check that reached the network would put GitHub in the read
    path — the drift call must answer from what the last fetch left behind."""
    seen: list[tuple[str, ...]] = []
    real = catalog._git

    def spy(configs_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
        seen.append(args)
        return real(configs_dir, *args)

    monkeypatch.setattr(catalog, "_git", spy)
    client = TestClient(create_app(serving_setup))
    assert client.get("/api/drift", headers=auth(READ_TOKEN)).status_code == 200
    forbidden = {"fetch", "pull", "ls-remote", "remote"}
    assert not [a for a in seen if forbidden & set(a)], seen


def test_converge_refuses_on_dirty_catalog(
    git_serving_setup: Settings, fake_docker: FakeDocker
) -> None:
    settings = git_serving_setup
    # Hand-edit a tracked file: the box would reconcile toward something that
    # is not in git.
    (settings.configs_dir / "ml-server" / "demo.args").write_text("hand-edited\n")
    client = TestClient(create_app(settings))

    resp = client.post("/api/converge", headers=auth(OPERATE_TOKEN))
    assert resp.status_code == 409
    assert resp.json()["detail"]["catalog_dirty"] is True
    assert not fake_docker.containers  # nothing started

    override = client.post(
        "/api/converge", params={"allow_dirty": True}, headers=auth(OPERATE_TOKEN)
    )
    assert override.status_code == 200
    assert "lm-alpha" in fake_docker.containers

    outcomes = {row["outcome"] for row in client.get("/api/audit", headers=auth(READ_TOKEN)).json()}
    assert "refused: dirty" in outcomes
    assert "dirty-override" in outcomes


@pytest.mark.usefixtures("fake_docker")
def test_sync_endpoint_scope_and_audit(git_serving_setup: Settings) -> None:
    client = TestClient(create_app(git_serving_setup))
    assert client.post("/api/catalog/sync", headers=auth(READ_TOKEN)).status_code == 403

    resp = client.post("/api/catalog/sync", headers=auth(OPERATE_TOKEN))
    assert resp.status_code == 200
    assert resp.json()["synced"] is True

    actions = [row["action"] for row in client.get("/api/audit", headers=auth(READ_TOKEN)).json()]
    assert "catalog:sync" in actions
