# sycl_jit_cache.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Keeps the device code the SYCL runtime compiles at a kernel's first launch in the build tree.

See cli/README.md.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from pathlib import Path

K_PERSISTENT_VARIABLE = "SYCL_CACHE_PERSISTENT"
K_DIRECTORY_VARIABLE = "SYCL_CACHE_DIR"
K_CACHE_DIR = "sycl_cache"


def keep_jit_cache(env: MutableMapping[str, str], build_dir: Path) -> None:
    """Points the SYCL runtime's persistent cache at *build_dir*, unless *env* already names one.

    Args:
        env: The environment a program of *build_dir* runs under; a value already set is kept.
        build_dir: The build tree whose programs share the cache.
    """
    env.setdefault(K_PERSISTENT_VARIABLE, "1")
    env.setdefault(K_DIRECTORY_VARIABLE, str(build_dir / K_CACHE_DIR))
