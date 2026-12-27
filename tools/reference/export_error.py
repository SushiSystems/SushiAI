# export_error.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds the errors every reference export reports to its entry point."""

from __future__ import annotations


class ExportError(Exception):
    """Reports a failure of the reference export."""


class PinMismatchError(ExportError):
    """Reports an installed reference package that is not the pinned one."""


class ReferenceMismatchError(ExportError):
    """Reports an exported tensor that differs from what the reference returned."""
