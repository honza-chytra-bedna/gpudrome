# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The shipped examples must load with the real parsers, or they rot unnoticed."""

import shutil
from pathlib import Path

from gpudrome import reconcile
from gpudrome.api import _catalog
from gpudrome.dispatch.config import DispatchConfig
from gpudrome.joblane.service import upstream_port
from gpudrome.joblane.spec import JobTypes
from gpudrome.settings import Settings

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_the_example_catalog_is_startable(settings: Settings) -> None:
    shutil.copytree(EXAMPLES / "catalog", settings.configs_dir)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / "your-model.gguf").touch()
    cat = _catalog(settings)
    assert {name: entry.issues for name, entry in cat.items()} == {
        "chat": [],
        "batch-example": [],
    }
    image = reconcile.load_engine_image(settings.desired_state_file)
    assert image is not None
    assert reconcile.floating_tag_warning(image) is None
    spec = cat["batch-example"].spec
    assert spec is not None
    assert spec.one_shot


def test_the_dispatcher_examples_parse_and_agree(settings: Settings) -> None:
    config = DispatchConfig.model_validate_json((EXAMPLES / "dispatch.json").read_text())
    types = JobTypes.model_validate_json((EXAMPLES / "jobtypes.json").read_text())
    shutil.copytree(EXAMPLES / "catalog", settings.configs_dir)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / "your-model.gguf").touch()
    for job_type in types.types.values():
        assert job_type.job_class in config.classes
        spec = _catalog(settings)[job_type.profile].spec
        assert spec is not None
        assert spec.port == upstream_port(config)
