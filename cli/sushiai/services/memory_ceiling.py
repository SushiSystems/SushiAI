# memory_ceiling.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Applies the memory ceiling of a test or a run and reports it."""

from __future__ import annotations

import os

from .. import memory_limit
from .service_console import ServiceConsole


def enter_memory_limit(console: ServiceConsole, limit_gb: float | None) -> bool:
    """Applies the memory ceiling of a test or a run; returns False when it is refused."""
    try:
        limit = memory_limit.resolve_limit_bytes(
            limit_gb, dict(os.environ), memory_limit.physical_memory_bytes())
        if memory_limit.apply_limit(limit):
            console.info(f"Memory limit: {limit / memory_limit.K_BYTES_PER_GB:.1f} GB")
    except memory_limit.LimitError as error:
        console.error(str(error))
        return False
    return True
