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
from sushiai.services.sanitizer import Sanitizer


@pytest.mark.small
@pytest.mark.parametrize(("build_type", "sanitizer", "tree"), [
    ("release", None, "default-release"),
    ("debug", None, "default-debug"),
    ("debug", Sanitizer.address_undefined, "asan-debug"),
    ("release", Sanitizer.thread, "tsan-release"),
    ("debug", Sanitizer.none, "default-debug"),
])
def test_each_build_type_and_sanitizer_has_a_tree_of_its_own(build_type, sanitizer, tree):
    """A build type and a sanitizer set name one folder under build/."""
    root = Path("checkout")
    assert TreeChoice(build_type, sanitizer).directory(root) == root / "build" / tree


@pytest.mark.small
@pytest.mark.parametrize(("build_type", "sanitizer", "tree"), [
    ("release", None, "distributed-release"),
    ("debug", Sanitizer.address_undefined, "asan-distributed-debug"),
])
def test_a_distributed_build_has_a_tree_of_its_own(build_type, sanitizer, tree):
    """The feature's word comes after the sanitizer and before the build type."""
    root = Path("checkout")
    found = TreeChoice(build_type, sanitizer, distributed=True).directory(root)
    assert found == root / "build" / tree


@pytest.mark.small
def test_a_toolchain_other_than_the_default_has_a_tree_of_its_own():
    """Its word comes before the feature's, and the commands that name the tree select it."""
    choice = TreeChoice("debug", Sanitizer.address_undefined, True, "sushisycl")
    assert choice.directory(Path("checkout")).name == "asan-sushisycl-distributed-debug"
    assert choice.clean_command() == ("sa clean --type debug --toolchain sushisycl "
                                      "--sanitize address-undefined --distributed --yes")
    assert choice.build_command() == "sa build --type debug --sanitize address-undefined --distributed"


@pytest.mark.small
def test_a_build_for_any_machine_has_a_tree_of_its_own():
    """Its word comes last, and the commands that name the tree select it."""
    choice = TreeChoice("release", purpose=Purpose.ANY_MACHINE)
    assert choice.directory(Path("checkout")).name == "any-machine-release"
    assert choice.build_command() == "sa build --type release --runs-on any-machine"
    assert choice.clean_command() == (
        "sa clean --type release --toolchain intel-llvm --any-machine --yes")
