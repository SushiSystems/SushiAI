# test_build_trees.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests that each build type and sanitizer set has a tree of its own."""

from __future__ import annotations

from pathlib import Path

import pytest
from sushicore.build_purpose import Purpose

from sushiai.services.build_trees import TreeChoice
from sushiai.services.build_type import BuildType
from sushiai.services.sanitizer import Sanitizer


@pytest.mark.small
@pytest.mark.parametrize(("build_type", "sanitizer", "tree"), [
    (BuildType.release, None, "default-release"),
    (BuildType.debug, None, "default-debug"),
    (BuildType.debug, Sanitizer.address_undefined, "asan-debug"),
    (BuildType.release, Sanitizer.thread, "tsan-release"),
    (BuildType.debug, Sanitizer.none, "default-debug"),
])
def test_each_build_type_and_sanitizer_has_a_tree_of_its_own(build_type, sanitizer, tree):
    """A build type and a sanitizer set name one folder under build/."""
    root = Path("checkout")
    assert TreeChoice(build_type, sanitizer).directory(root) == root / "build" / tree


@pytest.mark.small
@pytest.mark.parametrize(("build_type", "sanitizer", "tree"), [
    (BuildType.release, None, "distributed-release"),
    (BuildType.debug, Sanitizer.address_undefined, "asan-distributed-debug"),
])
def test_a_distributed_build_has_a_tree_of_its_own(build_type, sanitizer, tree):
    """The feature's word comes after the sanitizer and before the build type."""
    root = Path("checkout")
    found = TreeChoice(build_type, sanitizer, distributed=True).directory(root)
    assert found == root / "build" / tree


@pytest.mark.small
def test_a_toolchain_other_than_the_default_has_a_tree_of_its_own():
    """Its word comes before the feature's, and the commands that name the tree select it."""
    choice = TreeChoice(BuildType.debug, Sanitizer.address_undefined, True, "sushisycl")
    assert choice.directory(Path("checkout")).name == "asan-sushisycl-distributed-debug"
    assert choice.clean_command() == ("sa clean --type debug --toolchain sushisycl "
                                      "--sanitize address-undefined --distributed --yes")
    assert choice.build_command() == "sa build --type debug --sanitize address-undefined --distributed"


@pytest.mark.small
def test_a_build_for_any_machine_has_a_tree_of_its_own():
    """Its word comes last, and the commands that name the tree select it."""
    choice = TreeChoice(BuildType.release, runs_on=Purpose.ANY_MACHINE)
    assert choice.directory(Path("checkout")).name == "any-machine-release"
    assert choice.build_command() == "sa build --type release --runs-on any-machine"
    assert choice.clean_command() == (
        "sa clean --type release --toolchain intel-llvm --any-machine --yes")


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
