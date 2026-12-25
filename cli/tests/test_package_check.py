# test_package_check.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests what the package check reports when the disk refuses, and which packages it takes."""

from __future__ import annotations

from pathlib import Path

import pytest
from sushicore.provision.sushi_packages import PackageError

from sushiai.services import library_packages
from sushiai.services.build_trees import TreeChoice
from sushiai.services.build_type import K_DEFAULT_TYPE
from sushiai.services.consumer_libraries import deploy_libraries
from sushiai.services.package_check import check_package
from sushiai.services.sanitizer import Sanitizer
from sushiai.services.suite import Suite
from sushiai.services.testing import test as run_tests

from recorded_tools import Recorded, offline_config, recorded_tools


@pytest.fixture
def recorded() -> Recorded:
    """Returns a toolbox that records its console and its commands."""
    return recorded_tools()


@pytest.mark.medium
def test_the_package_suite_stops_on_a_stale_prefix_it_could_not_remove(recorded, tmp_path):
    """A prefix left by an earlier run that cannot be removed ends the suite before install."""
    prefix = tmp_path / "build" / "package" / "prefix"
    prefix.parent.mkdir(parents=True)
    prefix.write_text("a file where a folder was", encoding="utf-8")
    assert check_package(recorded.tools, offline_config(), tmp_path, tmp_path / "build", {}) == 1
    assert recorded.runner.commands == []
    assert str(prefix) in recorded.errors()[0]


@pytest.mark.medium
def test_staging_a_library_that_cannot_be_copied_is_one_error(recorded, tmp_path):
    """A library that cannot be copied is reported with its name instead of raised."""
    prefix, dest = tmp_path / "prefix", tmp_path / "dest"
    (prefix / "bin" / "sushiai.dll").mkdir(parents=True)
    dest.mkdir()
    cfg = offline_config("windows")
    assert deploy_libraries(recorded.console, cfg, tmp_path, prefix, dest) is False
    assert len(recorded.errors()) == 1 and "sushiai.dll" in recorded.errors()[0]


@pytest.mark.medium
@pytest.mark.parametrize("sanitizer", [None, Sanitizer.thread, Sanitizer.address_undefined])
def test_the_consumer_takes_the_packages_of_the_trees_sanitizer(sanitizer, recorded, project_root,
                                                                monkeypatch):
    """The consumer of a ThreadSanitizer tree was handed packages without the instrumentation."""
    asked: list[Sanitizer | None] = []

    def refuse(*args, **_kwargs):
        """Records the sanitizer the packages are asked for and ends the check."""
        asked.append(args[8])
        raise PackageError("enough")

    monkeypatch.setattr(library_packages, "resolve", refuse)
    TreeChoice(K_DEFAULT_TYPE.value, sanitizer).directory(project_root).mkdir(parents=True)

    assert run_tests(recorded.tools, Suite.package, memory_limit_gb=0.0, sanitizer=sanitizer) == 1
    assert asked == [sanitizer]
