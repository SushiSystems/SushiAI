# configure_arguments.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Writes the cmake arguments of a configure of SushiAI and of its package consumer.

The reasoning is in cli/README.md under "services/configure_arguments.py".
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sushicore.provision.sushi_packages import PackageSet, configure_arguments
from sushicore.toolchain_args import vcpkg_prefix
from sushicore.toolchain_tree import toolchain_definition

from ..config import Config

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


def toolchain_arguments(cfg: Config, root: Path) -> list[str]:
    """Returns the toolchain and host-tool flags both configures share.

    CMAKE_PREFIX_PATH and the package folders are left out: each configure sets its own.
    """
    args = [
        toolchain_definition(cfg.toolchain),
        f"-DCMAKE_CXX_COMPILER={cfg.resolved_compiler(root)}",
        *cfg.sycl_toolchain().definitions(cfg.toolchain_search(root)),
    ]
    if cfg.is_windows:
        if cfg.ninja_exe:
            args.append(f"-DCMAKE_MAKE_PROGRAM={cfg.expand(cfg.ninja_exe)}")
        if cfg.pkgconf_exe:
            args.append(f"-DPKG_CONFIG_EXECUTABLE={cfg.expand(cfg.pkgconf_exe)}")
        if cfg.rc_exe:
            args.append(f"-DCMAKE_RC_COMPILER={cfg.expand(cfg.rc_exe)}")

    vcpkg = cfg.resolved_vcpkg(root)
    if vcpkg:
        args += [
            f"-DCMAKE_TOOLCHAIN_FILE={vcpkg}/scripts/buildsystems/vcpkg.cmake",
            f"-DVCPKG_ROOT={vcpkg}",
        ]
        if cfg.is_windows:
            args.append(f"-DVCPKG_TARGET_TRIPLET={cfg.vcpkg_triplet}")

    return args


def project_arguments(cfg: Config, root: Path, packages: PackageSet) -> list[str]:
    """Returns the flags of SushiAI's own configure: the packages, the toolchain and vcpkg's prefix."""
    prefix = vcpkg_prefix(cfg, root) if cfg.is_windows else ""
    return [*configure_arguments(cfg, root, packages), *toolchain_arguments(cfg, root),
            *([f"-DCMAKE_PREFIX_PATH={prefix}"] if prefix else [])]


def consumer_arguments(cfg: Config, root: Path, packages: PackageSet, prefix: Path) -> list[str]:
    """Returns the flags of the package consumer's configure, which finds SushiAI under *prefix*."""
    vcpkg = vcpkg_prefix(cfg, root) if cfg.is_windows else ""
    return [f"-DCMAKE_PREFIX_PATH={';'.join(str(path) for path in (prefix, vcpkg) if path)}",
            *configure_arguments(cfg, root, packages), *toolchain_arguments(cfg, root)]
