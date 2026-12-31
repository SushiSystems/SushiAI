# test_build_trees.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests that each build type and sanitizer set has a tree of its own."""

from __future__ import annotations

from pathlib import Path

import pytest
from sushicore.build_purpose import Purpose
from sushicore.provision.config import K_DEFAULT_TOOLCHAIN

from sushiai.services.build_trees import TreeChoice
from sushiai.services.build_type import BuildType
from sushiai.services.sanitizer import Sanitizer


@pytest.mark.small
@pytest.mark.parametrize(("build_type", "sanitizer", "tree"), [
    (BuildType.release, None, f"{K_DEFAULT_TOOLCHAIN}-release"),
    (BuildType.debug, None, f"{K_DEFAULT_TOOLCHAIN}-debug"),
    (BuildType.debug, Sanitizer.address_undefined, f"{K_DEFAULT_TOOLCHAIN}-debug-asan"),
    (BuildType.release, Sanitizer.thread, f"{K_DEFAULT_TOOLCHAIN}-release-tsan"),
    (BuildType.debug, Sanitizer.none, f"{K_DEFAULT_TOOLCHAIN}-debug"),
])
def test_each_build_type_and_sanitizer_has_a_tree_of_its_own(build_type, sanitizer, tree):
    """A build type and a sanitizer set name one folder under build/."""
    root = Path("checkout")
    assert TreeChoice(build_type, sanitizer).directory(root) == root / "build" / tree


@pytest.mark.small
@pytest.mark.parametrize(("build_type", "sanitizer", "tree"), [
    (BuildType.release, None, f"{K_DEFAULT_TOOLCHAIN}-release-distributed"),
    (BuildType.debug, Sanitizer.address_undefined, f"{K_DEFAULT_TOOLCHAIN}-debug-asan-distributed"),
])
def test_a_distributed_build_has_a_tree_of_its_own(build_type, sanitizer, tree):
    """The feature's word comes after the build type and the sanitizer."""
    root = Path("checkout")
    found = TreeChoice(build_type, sanitizer, distributed=True).directory(root)
    assert found == root / "build" / tree


@pytest.mark.small
def test_each_toolchain_has_a_tree_of_its_own():
    """Its word comes first, and the commands that name the tree select it."""
    choice = TreeChoice(BuildType.debug, Sanitizer.address_undefined, True, "sushisycl")
    assert choice.directory(Path("checkout")).name == "sushisycl-debug-asan-distributed"
    assert choice.clean_command() == ("sa clean --type debug --toolchain sushisycl "
                                      "--sanitize address-undefined --distributed --yes")
    assert choice.build_command() == "sa build --type debug --sanitize address-undefined --distributed"


@pytest.mark.small
def test_a_build_for_any_machine_has_a_tree_of_its_own():
    """Its word comes last, and the commands that name the tree select it."""
    choice = TreeChoice(BuildType.release, runs_on=Purpose.ANY_MACHINE)
    assert choice.directory(Path("checkout")).name == f"{K_DEFAULT_TOOLCHAIN}-release-any-machine"
    assert choice.build_command() == "sa build --type release --runs-on any-machine"
    assert choice.clean_command() == (
        f"sa clean --type release --toolchain {K_DEFAULT_TOOLCHAIN} --any-machine --yes")


@pytest.mark.small
@pytest.mark.parametrize(("asked", "setting", "purpose"), [
    (None, "", Purpose.THIS_MACHINE),
    (None, "any-machine", Purpose.ANY_MACHINE),
    (Purpose.THIS_MACHINE, "any-machine", Purpose.THIS_MACHINE),
])
def test_the_settings_answer_what_a_choice_leaves_open(asked, setting, purpose):
    """The toolchain is the settings', and so is the purpose unless the choice states one."""
    chosen = TreeChoice(runs_on=asked).built_with("sushisycl", setting)
    assert (chosen.toolchain, chosen.purpose) == ("sushisycl", purpose)


@pytest.mark.medium
def test_a_tree_configured_under_its_former_name_is_used_on(tmp_path):
    """A tree of an earlier release keeps its objects and is not made again for its name."""
    former = tmp_path / "build" / "sushisycl-distributed-release"
    former.mkdir(parents=True)
    (former / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=x\n", encoding="utf-8")
    choice = TreeChoice(BuildType.release, distributed=True, toolchain="sushisycl")
    assert choice.directory(tmp_path) == former
