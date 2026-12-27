# build.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Configures and builds a tree of SushiAI through cmake.

The reasoning is in cli/README.md under "services/build.py".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sushicore import build_admission, build_report
from sushicore.build_purpose import Purpose, choose_purpose
from sushicore.job_resolution import resolve_jobs
from sushicore.ninja_log import NinjaLogMark, mark_ninja_log
from sushicore.provision.sushi_packages import PackageError, PackageSet
from sushicore.toolchain_tree import refuse_another_toolchain
from sushicore.tree_guard import VariantClaim, refuse_unfit_tree

from ..config import Config, find_project_root
from . import library_packages
from .build_trees import K_TREE_VARIANTS, TreeChoice
from .build_type import K_CMAKE_BUILD_TYPE, BuildType
from .caller_defines import K_LEAN_DEFINES, DefineError, define_arguments
from .configure_arguments import project_arguments
from .sanitizer import Sanitizer, sanitize_define
from .service_console import ServiceConsole
from .sycl_targets import read_sycl_targets, record_sycl_targets
from .toolbox import Toolbox


@dataclass(frozen=True, slots=True)
class _Request:
    """What one build works on.

    Attributes:
        root: The project root.
        cfg: The resolved configuration.
        tree: The tree that is configured and compiled.
        build_type: The value of CMAKE_BUILD_TYPE.
        environment: The environment cmake and the compiler run under.
    """

    root: Path
    cfg: Config
    tree: Path
    build_type: str
    environment: dict[str, str]


def build(tools: Toolbox, build_type: BuildType,
          defines: Sequence[str] | None = None,
          sanitizer: Sanitizer | None = None,
          distributed: bool = False,
          sycl_targets: str | None = None,
          report: bool = False,
          jobs: int | None = None,
          build_dir: str | Path | None = None,
          lean: bool = False,
          runs_on: Purpose | None = None) -> int:
    """Configures and builds the tree of *build_type*; a malformed -D entry returns 2.

    Args:
        sanitizer: Picks the tree and sets the sanitizers of its host code.
        distributed: Builds the distributed layer, in a tree of its own.
        sycl_targets: The device targets of the SushiBLAS package; the recorded ones when None.
        report: Prints and writes the measurements of the compile.
        jobs: The compile jobs; the build_jobs key when None, else the hardware threads.
        build_dir: The tree to build in, below the checkout; the tree of the type when None.
        lean: Skips tests, programs and examples, as a package is built.
        runs_on: The machines to build for; the settings when None, else this machine.

    Raises:
        sushicore.errors.ConfigError: The tree was configured as another build type or with
            another toolchain, or a -D entry sets CMAKE_BUILD_TYPE.
        sushicore.build_admission.BuildStoppedError: The gate's stop file exists.
    """
    console = tools.console
    console.header("Project Build")
    K_TREE_VARIANTS.refuse_defines(defines or ())
    root, cfg = find_project_root(), tools.load_config()
    choice = TreeChoice(build_type.value, sanitizer, distributed, cfg.toolchain,
                        choose_purpose("build", cfg.runs_on, runs_on))
    try:
        define_args = define_arguments([
            *(K_LEAN_DEFINES if lean else ()), *(defines or ()), *sanitize_define(sanitizer),
            *K_TREE_VARIANTS.defines(choice.features)])
    except DefineError as error:
        console.error(str(error))
        return 2

    tree = root / build_dir if build_dir is not None else choice.directory(root)
    _refuse_tree(tools, cfg, root, tree, choice, defines or (), names_its_tree=build_dir is not None)
    console.info(f"SYCL toolchain: {cfg.toolchain} ({cfg.resolved_compiler(root)})")
    request = _Request(root, cfg, tree, K_CMAKE_BUILD_TYPE[build_type],
                       tools.load_build_env(cfg, tree))
    fresh = tools.driver.needs_configure(tree, cfg.generator, root=root)
    console.info(f"Configuring CMake... (type={build_type.value})" if fresh
                 else "Reconfiguring in place...")

    targets = sycl_targets if sycl_targets is not None else read_sycl_targets(tree)
    try:
        packages = library_packages.resolve(
            cfg, root, build_type.value, cfg.resolved_compiler(root), distributed, targets,
            console.info, console.warn, sanitizer, choice.purpose)
    except PackageError as error:
        console.error(str(error))
        return 1
    code = _configure(tools, request, packages, define_args)
    if code != 0:
        return code
    record_sycl_targets(tree, targets)
    return _compile(tools, request, jobs, report)


def _refuse_tree(tools: Toolbox, cfg: Config, root: Path, tree: Path, choice: TreeChoice,
                 defines: Sequence[str], names_its_tree: bool) -> None:
    """Refuses a tree CMake cannot turn into the one *choice* names.

    Args:
        names_its_tree: The caller named the tree, so its name claims no variant.
    """
    claim = None if names_its_tree else VariantClaim(
        K_TREE_VARIANTS, choice.features, choice.clean_command())
    refuse_unfit_tree(tools.driver, tree,
                      build_type=K_CMAKE_BUILD_TYPE[BuildType(choice.build_type)],
                      generator=cfg.generator, source=root, program="sa", defines=defines,
                      variant=claim)
    refuse_another_toolchain(tree, cfg.toolchain)


def _configure(tools: Toolbox, request: _Request, packages: PackageSet,
               define_args: Sequence[str]) -> int:
    """Configures the tree against *packages* and returns CMake's exit code.

    The folders the packages load from go first on the search path of the environment, and are
    recorded in the tree. *define_args* come last, so no default outranks a caller's -D.
    """
    cfg, tree = request.cfg, request.tree
    run_dirs = packages.run_dirs(cfg.platform)
    library_packages.prepend_run_dirs(cfg, request.environment, run_dirs)
    launchers = build_admission.launcher_defines(tree, build_admission.compiler_cache(cfg.ccache_exe))
    code = tools.driver.configure(
        [tools.driver.cmake(cfg), "-S", str(request.root), "-B", str(tree), "-G", cfg.generator,
         f"-DCMAKE_BUILD_TYPE={request.build_type}",
         *project_arguments(cfg, request.root, packages),
         *(f"-D{entry}" for entry in launchers), *define_args],
        cwd=request.root, env=request.environment)
    if code != 0:
        tools.console.error("CMake configure failed.")
        return code
    library_packages.record_run_dirs(tree, run_dirs)
    return 0


def _compile(tools: Toolbox, request: _Request, jobs: int | None, report: bool) -> int:
    """Compiles the configured tree and returns the exit code."""
    console, cfg = tools.console, request.cfg
    console.info("Building...")
    mark = mark_ninja_log(request.tree)
    code = tools.driver.compile(
        cfg, request.tree, cwd=request.root, env=request.environment, config=request.build_type,
        jobs=resolve_jobs(jobs, cfg.build_jobs, build_admission.hardware_threads))
    if report:
        _print_report(console, request.tree, mark)
    if code == 0:
        console.success("Build completed successfully!")
    else:
        console.error("Build failed.")
    return code


def _print_report(console: ServiceConsole, tree: Path, mark: NinjaLogMark) -> None:
    """Prints the measurements of the compile that wrote to the log of *tree* after *mark*."""
    measured = build_report.of_build(tree, mark, build_admission.state_dir(tree))
    for line in measured.lines():
        console.info(line)
    console.info(f"Report: {measured.write(tree)}")
