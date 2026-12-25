# build_type.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the build types `sa` builds and the CMake build type of each."""

from __future__ import annotations

import enum

from sushicore.build_tree import K_DEFAULT_BUILD_TYPE


class BuildType(str, enum.Enum):
    """Names the build types `--type` takes."""

    release = "release"
    debug = "debug"
    relwithdebinfo = "relwithdebinfo"


#: The build type of a command that names none, taken from sushicore's rule.
K_DEFAULT_TYPE = BuildType(K_DEFAULT_BUILD_TYPE.lower())

#: The value of CMAKE_BUILD_TYPE of each build type.
K_CMAKE_BUILD_TYPE = {
    BuildType.release: "Release",
    BuildType.debug: "Debug",
    BuildType.relwithdebinfo: "RelWithDebInfo",
}
