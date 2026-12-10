# test_sycl_jit_cache.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests that a program `sa` runs keeps the SYCL runtime's compiled kernels in its build tree."""

from __future__ import annotations

from pathlib import Path

import pytest

from sushiai.services.sycl_jit_cache import keep_jit_cache


@pytest.mark.small
def test_an_empty_environment_caches_in_the_build_tree() -> None:
    env: dict[str, str] = {}

    keep_jit_cache(env, Path("tree"))

    assert env == {"SYCL_CACHE_PERSISTENT": "1", "SYCL_CACHE_DIR": str(Path("tree") / "sycl_cache")}


@pytest.mark.small
def test_a_cache_the_environment_names_is_kept() -> None:
    env = {"SYCL_CACHE_PERSISTENT": "0", "SYCL_CACHE_DIR": "elsewhere"}

    keep_jit_cache(env, Path("tree"))

    assert env == {"SYCL_CACHE_PERSISTENT": "0", "SYCL_CACHE_DIR": "elsewhere"}
