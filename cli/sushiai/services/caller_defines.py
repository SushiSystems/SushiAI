# caller_defines.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Turns the VAR=VALUE entries of `sa build` into cmake arguments."""

from __future__ import annotations

from collections.abc import Sequence

#: What `sa build --lean` sets: the libraries, the importer and what a consumer loads with them.
K_LEAN_DEFINES = ("SA_BUILD_TESTS=OFF", "SA_BUILD_APPLICATIONS=OFF", "SA_BUILD_IMPORTER=ON",
                  "SA_INSTALL_RUNTIME=ON")


class DefineError(ValueError):
    """Reports a -D entry that is not VAR=VALUE."""


def define_arguments(defines: Sequence[str]) -> list[str]:
    """Returns one -D argument per entry of *defines*.

    Raises:
        DefineError: An entry is not VAR=VALUE.
    """
    for entry in defines:
        if "=" not in entry:
            raise DefineError(
                f"-D expects VAR=VALUE, got {entry!r}. "
                "Use VAR= to clear a variable.")
    return [f"-D{entry}" for entry in defines]
