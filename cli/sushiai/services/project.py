# project.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs SushiAI's build, test, run, demo, clean and docs commands through cmake and ctest.

The reasoning is in cli/README.md under "services/project.py".
"""

from __future__ import annotations

import enum
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sushicore import build_admission, build_report
from sushicore.build_tree import K_DEFAULT_BUILD_TYPE
from sushicore.cmake_cache import cached_value
from sushicore.cmake_driver import CMakeDriver
from sushicore.errors import ProjectRootNotFoundError
from sushicore.example_catalog import ExampleCatalog
from sushicore.job_resolution import resolve_jobs
from sushicore.ninja_log import NinjaLogMark, mark_ninja_log
from sushicore.testing import ModuleTests, TestLabel, run_tests, select_labels
from sushicore.testing.program_runner import ProgramRunner
from sushicore.provision.sushi_packages import PackageError, PackageSet, configure_arguments
from sushicore.sycl_jit_cache import keep_jit_cache
from sushicore.toolchain_args import vcpkg_prefix as _vcpkg_prefix
from sushicore.toolchain_tree import refuse_another_toolchain, toolchain_definition
from sushicore.tree_guard import VariantClaim, refuse_unfit_tree

from .. import memory_limit
from ..config import PROFILE, Config, find_project_root
from . import build_trees, discovery, library_packages
from .build_trees import TreeChoice
from .distributed import K_DISTRIBUTED_VARIABLE
from .sanitizer import Sanitizer, sanitize_define
from .service_console import ServiceConsole
from .sycl_targets import read_sycl_targets, record_sycl_targets
from .toolbox import Toolbox


class BuildType(str, enum.Enum):
    release = "release"
    debug = "debug"
    relwithdebinfo = "relwithdebinfo"


#: The build type of a command that names none, taken from sushicore's rule.
K_DEFAULT_TYPE = BuildType(K_DEFAULT_BUILD_TYPE.lower())


class Suite(str, enum.Enum):
    # The sizes tests/CMakeLists.txt labels every case with; see the testing skill.
    small = "small"
    medium = "medium"
    large = "large"
    quarantined = "quarantined"
    gating = "gating"   # small and medium, leaving the quarantined out
    all = "all"

    # package is neither a CTest label nor part of all; see test_package.
    package = "package"


# Suite.all and Suite.package are absent on purpose; see cli/README.md.
_SUITE_LABELS = {
    Suite.small: (TestLabel.SMALL,),
    Suite.medium: (TestLabel.MEDIUM,),
    Suite.large: (TestLabel.LARGE,),
    Suite.quarantined: (TestLabel.QUARANTINED,),
    Suite.gating: (),  # no label: the shared default, small and medium without the quarantined
}


# Each demo name maps to an executable of its own; see cli/README.md.
_DEMO_TARGETS = {
    "mlp": "sushiai_demo_mlp",
}

_CMAKE_BUILD_TYPE = {
    BuildType.release: "Release",
    BuildType.debug: "Debug",
    BuildType.relwithdebinfo: "RelWithDebInfo",
}


class DefineError(ValueError):
    """Reports a -D entry that is not VAR=VALUE."""


def _build_root(root: Path) -> Path:
    """Returns the folder that holds every build tree, the gate's state and the generated docs."""
    return root / "build"


def _built_tree(console: ServiceConsole, root: Path, choice: TreeChoice) -> Path | None:
    """Returns the tree of *choice*, or None after naming the command to run."""
    tree = choice.directory(root)
    if tree.is_dir():
        return tree
    console.error(f"{tree} not found. Run `{choice.build_command()}` first.")
    return None


def _is_distributed(build_dir: Path) -> bool:
    """Returns whether the tree at *build_dir* was configured with the distribution module."""
    return cached_value(build_dir, K_DISTRIBUTED_VARIABLE) == "ON"


def _sycl_targets(build_dir: Path, requested: str | None) -> str:
    """Returns the device target list: *requested*, else what the tree recorded, else none."""
    if requested is not None:
        return requested
    return read_sycl_targets(build_dir)


def _run_env(tools: Toolbox, cfg: Config, build_dir: Path) -> dict[str, str]:
    """Returns the environment a binary of *build_dir* runs under.

    It is the build environment with the run-time folders of the packages the tree linked first
    on the search path, so that no command that runs a binary resolves the packages again, and
    the SYCL runtime's persistent cache in the tree.
    """
    env = tools.load_build_env(cfg, build_dir)
    library_packages.prepend_run_dirs(cfg, env, library_packages.read_run_dirs(build_dir))
    keep_jit_cache(env, build_dir)
    return env


def _toolchain_args(cfg: Config, root: Path) -> list[str]:
    """The toolchain and host-tool flags every configure in this tree must share.

    Used by the project's own configure and by the package consumer's (see
    :func:`test_package`). They are factored out rather than written twice
    because the consumer configure is precisely where a missing one costs an
    hour to diagnose: the public headers need the SYCL-aware clang++ to parse
    at all, clang-cl's CMake platform module insists on a resource compiler,
    and vcpkg's toolchain file is what puts hwloc where find_package can see
    it. A copy of this list would drift the moment one of the two configures
    gained a flag, and the package suite would then start failing for reasons
    that have nothing to do with packaging.

    CMAKE_PREFIX_PATH is deliberately absent: it is the one setting the two
    configures legitimately disagree on, since the consumer must also see the
    install prefix. Each caller sets its own. So are the
    package folders: each configure takes them from its own resolved packages, through
    :func:`configure_arguments`.

    @param cfg The resolved configuration.
    @param root The project root.
    @return The shared -D flags, in the order cmake should receive them.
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


def _define_args(defines: Sequence[str] | None) -> list[str]:
    """Returns one -D argument per entry of *defines*.

    Raises:
        DefineError: An entry is not VAR=VALUE.
    """
    for entry in defines or ():
        if "=" not in entry:
            raise DefineError(
                f"-D expects VAR=VALUE, got {entry!r}. "
                "Use VAR= to clear a variable.")
    return [f"-D{entry}" for entry in defines or ()]


def _remove_tree(console: ServiceConsole, path: Path) -> bool:
    """Removes the directory *path* and returns whether it is gone, reporting a failure."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return True
    except OSError as error:
        console.error(
            f"Could not remove {path}: {error}. "
            "Close the program that holds it open and run the command again.")
        return False
    return True


def _configure_args(tools: Toolbox, cfg: Config, root: Path, build_dir: Path, build_type: str,
                    packages: PackageSet, define_args: Sequence[str] = ()) -> list[str]:
    """Returns the cmake configure command, with *define_args* after every default."""
    args = [
        tools.driver.cmake(cfg), "-S", str(root), "-B", str(build_dir), "-G", cfg.generator,
        f"-DCMAKE_BUILD_TYPE={build_type}",
    ]
    # Each library package reaches CMake as <Package>_DIR; CMake never builds or downloads one.
    args += configure_arguments(cfg, root, packages)
    args += _toolchain_args(cfg, root)
    if cfg.is_windows and (prefix := _vcpkg_prefix(cfg, root)):
        args.append(f"-DCMAKE_PREFIX_PATH={prefix}")

    # A caller's -D comes last, so no default set above outranks it.
    return args + list(define_args)


#: What `sa build --lean` sets: the libraries, the importer and what a consumer loads with them.
K_LEAN_DEFINES = ("SA_BUILD_TESTS=OFF", "SA_BUILD_APPLICATIONS=OFF", "SA_BUILD_IMPORTER=ON",
                  "SA_INSTALL_RUNTIME=ON")


def build(tools: Toolbox, build_type: BuildType,
          defines: Sequence[str] | None = None,
          sanitizer: Sanitizer | None = None,
          distributed: bool = False,
          sycl_targets: str | None = None,
          report: bool = False,
          jobs: int | None = None,
          build_dir: str | Path | None = None,
          lean: bool = False) -> int:
    """Configures and builds the tree of *build_type*; a malformed -D entry returns 2.

    *sanitizer* picks the tree and sets the sanitizers of its host code, *distributed* builds the
    distributed layer in a tree of its own, and *sycl_targets* sets the device targets of the
    SushiBLAS package; None keeps the recorded targets. *build_dir* overrides the tree location below the
    checkout, *lean* skips tests, programs and examples for consumer package builds, *report*
    prints and writes the measurements of the compile, and *jobs* replaces the hardware thread
    count the compile runs.

    Raises:
        sushicore.errors.ConfigError: The tree was configured as another build type or with
            another toolchain, or a -D entry sets CMAKE_BUILD_TYPE.
        sushicore.build_admission.BuildStoppedError: The gate's stop file exists.
    """
    console = tools.console
    console.header("Project Build")
    lean_defines = K_LEAN_DEFINES if lean else ()
    build_trees.K_TREE_VARIANTS.refuse_defines(defines or ())
    try:
        define_args = _define_args([*lean_defines, *(defines or ()), *sanitize_define(sanitizer),
                                    *build_trees.K_TREE_VARIANTS.defines(
                                        TreeChoice(build_type.value, sanitizer,
                                                   distributed).features)])
    except DefineError as error:
        console.error(str(error))
        return 2
    root = find_project_root()
    cfg = tools.load_config()
    choice = TreeChoice(build_type.value, sanitizer, distributed, cfg.toolchain)
    cmake_build_type = _CMAKE_BUILD_TYPE[build_type]
    if build_dir is not None:
        raw_dir = Path(build_dir)
        target_dir = raw_dir if raw_dir.is_absolute() else (root / raw_dir)
    else:
        target_dir = choice.directory(root)
    owns_name = build_dir is None
    build_dir = target_dir
    claim = VariantClaim(
        build_trees.K_TREE_VARIANTS, choice.features, choice.clean_command()) if owns_name else None
    refuse_unfit_tree(tools.driver, build_dir, build_type=cmake_build_type,
                      generator=cfg.generator, source=root, program="sa", defines=defines or (),
                      variant=claim)

    refuse_another_toolchain(build_dir, cfg.toolchain)

    console.info(f"SYCL toolchain: {cfg.toolchain} ({cfg.resolved_compiler(root)})")

    env = tools.load_build_env(cfg, build_dir)

    fresh = tools.driver.needs_configure(build_dir, cfg.generator, root=root)
    if fresh:
        console.info(f"Configuring CMake... (type={build_type.value})")
    else:
        console.info("Reconfiguring in place...")

    targets = _sycl_targets(build_dir, sycl_targets)
    try:
        packages = library_packages.resolve(
            cfg, root, build_type.value, cfg.resolved_compiler(root),
            distributed, targets, console.info, console.warn,
            sanitizer)
    except PackageError as error:
        console.error(str(error))
        return 1
    run_dirs = packages.run_dirs(cfg.platform)
    library_packages.prepend_run_dirs(cfg, env, run_dirs)

    launcher_args = [f"-D{entry}" for entry in build_admission.launcher_defines(
        build_dir, build_admission.compiler_cache(cfg.ccache_exe))]
    configure_args = _configure_args(tools, cfg, root, build_dir, cmake_build_type, packages,
                                     launcher_args + define_args)
    rc = tools.driver.configure(configure_args, cwd=root, env=env)
    if rc != 0:
        console.error("CMake configure failed.")
        return rc
    library_packages.record_run_dirs(build_dir, run_dirs)
    record_sycl_targets(build_dir, targets)

    console.info("Building...")
    mark = mark_ninja_log(build_dir)
    rc = tools.driver.compile(cfg, build_dir, cwd=root, env=env, config=cmake_build_type,
                         jobs=resolve_jobs(jobs, cfg.build_jobs, build_admission.hardware_threads))
    if report:
        _print_report(console, build_dir, mark)
    if rc == 0:
        console.success("Build completed successfully!")
    else:
        console.error("Build failed.")
    return rc


def _print_report(console: ServiceConsole, build_dir: Path, mark: NinjaLogMark) -> None:
    """Prints the measurements of the compile that wrote to the tree's log after *mark*."""
    measured = build_report.of_build(build_dir, mark, build_admission.state_dir(build_dir))
    for line in measured.lines():
        console.info(line)
    console.info(f"Report: {measured.write(build_dir)}")


def _enter_memory_limit(console: ServiceConsole, limit_gb: float | None) -> bool:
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


def test(tools: Toolbox, suite: Suite = Suite.gating, filter: str | None = None, repeat: int = 0,
         memory_limit_gb: float | None = None, cli: bool = False,
         jobs: int | None = None, build_type: BuildType = K_DEFAULT_TYPE,
         sanitizer: Sanitizer | None = None, distributed: bool = False) -> int:
    """Run the test suite via CTest labels.

    For GTest-level knobs (per-case filtering, shuffle, break-on-failure) run
    a tier's program directly: sa run sushiai_core_tests -- --gtest_filter=Small_Version.*

    ``package`` is the one suite that is not a CTest label; it delegates to
    :func:`test_package`, which builds a separate project. The tests run in the tree of
    *build_type* and *sanitizer*.
    """
    console = tools.console
    console.header("Project Test")
    root = find_project_root()
    if cli:
        return test_cli(tools, root, suite)
    cfg = tools.load_config()
    build_dir = _built_tree(
        console, root, TreeChoice(build_type.value, sanitizer, distributed, cfg.toolchain))
    if build_dir is None:
        return 1

    env = _run_env(tools, cfg, build_dir)
    if not _enter_memory_limit(console, memory_limit_gb):
        return 2

    if suite is Suite.package:
        if filter or repeat or jobs is not None:
            # All three are ctest knobs, and this suite runs no ctest.
            console.error("--filter, --repeat and --jobs do not apply to the package suite.")
            return 2
        return test_package(tools, cfg, root, build_dir, env)

    if suite is Suite.all:
        # all covers every CTest test, which leaves the package suite out.
        console.info(
            "'all' covers every CTest test. The package suite is not among them "
            "(it builds a separate project): run `sa test --label package`.")

    module = ModuleTests(
        profile=PROFILE, project_root=lambda: root, console=lambda: console,
        build_tree=lambda: build_dir, run=tools.runner.run,
        run_ctest=lambda directory, **options: tools.driver.ctest_run(
            cfg, directory, env, **options),
        run_program=ProgramRunner(build_dir, tools.runner.run, env),
        rebuilt=lambda directory: tools.driver.tree_is_current(cfg, directory, env),
        configured_jobs=lambda: cfg.build_jobs)
    # all and large name the large tests on purpose, so they are the two that lift its filter rule.
    labels = _SUITE_LABELS[suite] if suite is not Suite.all else (TestLabel.QUARANTINED,)
    return run_tests(module, select_labels(labels, every_size=suite is Suite.all), name_filter=filter,
                     repeat=repeat, jobs=jobs, every_size=suite in (Suite.all, Suite.large),
                     time_limits=sanitizer in (None, Sanitizer.none))


#: The pytest marker expression of each label; the gating run leaves the quarantined out.
_CLI_MARKERS = {
    Suite.small: "small",
    Suite.medium: "medium",
    Suite.large: "large",
    Suite.quarantined: "quarantined",
    Suite.gating: "(small or medium) and not quarantined",
}


def test_cli(tools: Toolbox, root: Path, suite: Suite) -> int:
    """Runs the pytest tests of this CLI that *suite* selects and returns pytest's code.

    ``all`` runs every CLI test; ``package`` has no CLI tests and returns 2.
    """
    if suite is Suite.package:
        tools.console.error("--cli takes a size label, not package.")
        return 2
    cmd = [sys.executable, "-m", "pytest", "-q"]
    if suite is not Suite.all:
        cmd += ["-m", _CLI_MARKERS[suite]]
    return tools.runner.run(cmd, root / "cli")


def _deploy_consumer_dlls(console: ServiceConsole, cfg: Config, root: Path, prefix: Path,
                          dest: Path, run_dirs: Sequence[str] = ()) -> bool:
    """Put the shared libraries the consumer needs beside its executable.

    In-tree targets get these from a POST_BUILD copy (see tests/CMakeLists.txt
    and applications/examples/CMakeLists.txt); a real out-of-tree consumer would deploy them
    itself, and this function is this CLI standing in for that consumer.
    Without them the binary exits with 0xC0000135 before reaching main, which
    looks like a package failure and is not one.

    Three sources, and the last one is the easy mistake. Everything in the
    prefix's bin/ is taken rather than a named list, since the prefix holds
    exactly what this project installed. The libraries of the SushiLog,
    SushiProfiler, SushiRuntime and SushiBLAS packages are taken from their
    run-time folders, since the prefix no longer holds them. hwloc is then taken from the vcpkg
    tree on top: SushiRuntime links it PRIVATE, so it is absent from the CMake
    *interface* and a consumer never names it - but PRIVATE is a link-time
    statement, not a load-time one, and hwloc-15.dll is in sushiruntime.dll's
    import table all the same. The loader does not read
    INTERFACE_LINK_LIBRARIES.

    @param cfg The resolved configuration.
    @param root The project root.
    @param prefix The install prefix the package was installed to.
    @param dest The directory holding the consumer executable.
    @param run_dirs The run-time folders of the library packages the project linked.
    @return False when a library could not be copied; the failure is already reported.
    """
    if not cfg.is_windows:
        return True  # ELF consumers resolve via RPATH; nothing to stage.

    sources = list((prefix / "bin").glob("*.dll"))
    for run_dir in run_dirs:
        sources += list(Path(run_dir).glob("*.dll"))
    if vcpkg_prefix := _vcpkg_prefix(cfg, root):
        sources += list(Path(vcpkg_prefix, "bin").glob("hwloc*.dll"))

    for dll in sources:
        try:
            shutil.copy2(dll, dest / dll.name)
        except OSError as error:
            console.error(
                f"Could not copy {dll.name} to {dest}: {error}. "
                "The consumer was not run.")
            return False
    console.info(f"Deployed {len(sources)} shared libraries beside the consumer.")
    return True


def _consumer_run_env(cfg: Config, root: Path, env: dict[str, str],
                      run_dirs: Sequence[str] = ()) -> dict[str, str]:
    """The build env with the vcpkg installed bin and the package folders removed from PATH.

    ``load_build_env`` prepends that directory precisely so sushiruntime.dll
    can find hwloc (see env.py). That is right for every in-tree binary and
    wrong for this one: with it on PATH the consumer loads whether or not
    :func:`_deploy_consumer_dlls` staged anything, so the deployment half of
    this suite would assert nothing and pass. A third party has no vcpkg tree
    on PATH, and the point of the package suite is to stop being a third party
    in name only.

    The run-time folders of the library packages go for the same reason: the
    consumer must load them from beside its executable.

    Only those entries are dropped. The bundled SYCL toolchain's bin stays -
    a consumer built with this compiler genuinely needs its redistributables,
    and removing it would be testing the toolchain's installer, not this
    package.

    @param cfg The resolved configuration.
    @param root The project root.
    @param env The snapshotted build environment.
    @param run_dirs The run-time folders of the library packages the project linked.
    @return A copy of *env* with the vcpkg bin and the package folders filtered out of PATH.
    """
    if not cfg.is_windows:
        return env

    dropped = {Path(entry) for entry in run_dirs}
    if vcpkg_prefix := _vcpkg_prefix(cfg, root):
        dropped.add(Path(vcpkg_prefix, "bin"))
    stripped = dict(env)
    for key, value in env.items():
        if key.upper() != "PATH":
            continue
        kept = [
            entry for entry in value.split(os.pathsep)
            if not entry or Path(entry) not in dropped
        ]
        stripped[key] = os.pathsep.join(kept)
    return stripped


def test_package(tools: Toolbox, cfg: Config, root: Path, build_dir: Path,
                 env: dict[str, str]) -> int:
    """Install the package and build tests/package/ against it, as a consumer would.

    This is the only test in the repo that exercises what ``find_package(SushiAI)``
    actually hands a third party, and it is the reason it cannot be a CTest label:
    a package that works only when the source tree happens to be next to it is not
    a package, so the consumer must configure from an install prefix with no access
    to this tree. It is also the only thing that would have caught a public header
    missing from the SushiAI.hpp umbrella, since every in-tree test includes the
    individual headers directly.

    The prefix holds SushiAI alone. SushiLog, SushiProfiler, SushiRuntime and
    SushiBLAS are packages of their own (see cmake/BLAS.cmake), so the consumer
    is handed the package folders the project's configure linked, and their
    libraries are staged from the run-time folders of those packages, where the
    find_dependency calls in SushiAIConfig.cmake then resolve from.

    Both intermediates live under build/, so `sa clean` reclaims them and nothing
    lands in the source tree.

    @param tools The console, the runner and the driver this suite works through.
    @param cfg The resolved configuration.
    @param root The project root.
    @param build_dir The project's own build tree, which must already be built.
    @param env The snapshotted build environment.
    @return 0 when the consumer builds and runs, non-zero otherwise.
    """
    console = tools.console
    driver = tools.driver
    build_type = cached_value(build_dir, "CMAKE_BUILD_TYPE") or K_DEFAULT_BUILD_TYPE
    prefix = build_dir / "package" / "prefix"
    consumer = build_dir / "package" / "consumer"

    # The prefix and the consumer directory start from nothing; see cli/README.md.
    for stale in (prefix, consumer):
        if not _remove_tree(console, stale):
            return 1

    console.info(f"Installing to {prefix}...")
    rc = tools.runner.run([driver.cmake(cfg), "--install", str(build_dir),
                      "--prefix", str(prefix), "--config", build_type], root, env)
    if rc != 0:
        console.error("Install failed; the package could not be staged.")
        return rc

    try:
        packages = library_packages.resolve(
            cfg, root, build_type.lower(), cfg.resolved_compiler(root),
            _is_distributed(build_dir), _sycl_targets(build_dir, None),
            console.info, console.warn)
    except PackageError as error:
        console.error(str(error))
        return 1

    prefix_path = str(prefix)
    if cfg.is_windows and (vcpkg_prefix := _vcpkg_prefix(cfg, root)):
        prefix_path = f"{prefix_path};{vcpkg_prefix}"

    console.info("Configuring the out-of-tree consumer...")
    configure = [
        driver.cmake(cfg), "-S", str(root / "tests" / "package"), "-B", str(consumer),
        "-G", cfg.generator,
        # The consumer leaves some shared toolchain flags unread; see cli/README.md.
        "--no-warn-unused-cli",
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DCMAKE_PREFIX_PATH={prefix_path}",
    ]
    configure += configure_arguments(cfg, root, packages)
    configure += _toolchain_args(cfg, root)
    rc = driver.configure(configure, cwd=root, env=env)
    if rc != 0:
        console.error(
            "The consumer could not configure against the installed package.\n"
            "  - a FATAL_ERROR above about leaked flags means the exported "
            "interface carries development-only options; see "
            "cmake/SushiAIBuildPolicy.cmake.\n"
            "  - a failed find_dependency means a library package is missing from "
            "the folders handed to the configure.")
        return rc

    console.info("Building the consumer...")
    rc = driver.compile(cfg, consumer, cwd=root, env=env, config=build_type,
                         jobs=resolve_jobs(None, cfg.build_jobs, build_admission.hardware_threads))
    if rc != 0:
        console.error(
            "The consumer failed to compile against the installed headers.\n"
            "  - a missing header means it is either not covered by "
            "install(DIRECTORY) in cmake/SushiAIModule.cmake, or not reachable from "
            "the modules/layers/umbrella/include/SushiAI/SushiAI.hpp umbrella.")
        return rc

    exe = discovery.match_by_name(consumer, "sushiai_package_consumer")
    if exe is None:
        console.error("Built the consumer but could not find its executable.")
        return 1

    if not _deploy_consumer_dlls(console, cfg, root, prefix, exe.parent,
                                 packages.run_dirs(cfg.platform)):
        return 1

    console.info(f"Executing: {exe.name}")
    rc = tools.runner.run([str(exe)], consumer, _consumer_run_env(cfg, root, env,
                                                           packages.run_dirs(cfg.platform)))
    if rc == 0:
        console.success("Package consumer built and ran against the install prefix.")
    else:
        console.error(
            "The package consumer failed at runtime.\n"
            "  - exit code 0xC0000135 (-1073741515) means the loader could not "
            "find a DLL, not that the package is broken: something in the "
            "install's import graph is not staged by _deploy_consumer_dlls.")
    return rc


def run(tools: Toolbox, target: str | None = None, sort: bool = False,
        app_args: list[str] | None = None, memory_limit_gb: float | None = None,
        build_type: BuildType = K_DEFAULT_TYPE, sanitizer: Sanitizer | None = None,
        list_all: bool = False, distributed: bool = False) -> int:
    """Runs an executable of the tree of *build_type* and *sanitizer*, forwarding *app_args*."""
    console = tools.console
    console.header("Project Run")
    root = find_project_root()
    cfg = tools.load_config()
    build_dir = _built_tree(
        console, root, TreeChoice(build_type.value, sanitizer, distributed, cfg.toolchain))
    if build_dir is None:
        return 1

    env = _run_env(tools, cfg, build_dir)

    exe = discovery.resolve(build_dir, console, examples=ExampleCatalog.in_project(root),
                            target=target, sort=sort, default=cfg.target_bin, list_all=list_all)
    if exe is None:
        return 1

    if not _enter_memory_limit(console, memory_limit_gb):
        return 2

    console.info(f"Executing: {exe.name}")
    console.console.print(f"[muted]{exe}[/muted]")
    return tools.runner.run([str(exe), *(app_args or [])], root, env)


def demo_target(name: str) -> str | None:
    """Returns the executable that is the demo *name*, or None for an unknown demo."""
    return _DEMO_TARGETS.get(name)


def is_built(tools: Toolbox, target: str) -> bool:
    """Returns whether the executable *target* exists in the default tree of the chosen toolchain."""
    try:
        root = find_project_root()
    except ProjectRootNotFoundError:
        return False
    choice = TreeChoice(K_DEFAULT_TYPE.value, toolchain=tools.load_config().toolchain)
    build_dir = choice.directory(root)
    return build_dir.is_dir() and discovery.match_by_name(build_dir, target) is not None


def demo(tools: Toolbox, name: str, app_args: Sequence[str] | None = None) -> int:
    """Runs the showcase demo *name* through :func:`run_app`; an unknown name returns 2."""
    target = demo_target(name)
    if target is None:
        tools.console.header(f"SushiAI Demo: {name}")
        available = ", ".join(sorted(_DEMO_TARGETS))
        tools.console.error(f"Unknown demo '{name}'. Available: {available}.")
        return 2
    return run_app(tools, target, f"SushiAI Demo: {name}", list(app_args or ()))


def run_app(tools: Toolbox, target: str, title: str, app_args: Sequence[str],
            distributed: bool = False) -> int:
    """Runs the built program *target* of the default or the distributed tree with *app_args*.

    Returns:
        1 when the tree or the program is missing, otherwise the program's own exit code.
    """
    console = tools.console
    console.header(title)

    root = find_project_root()
    cfg = tools.load_config()
    build_dir = _built_tree(
        console, root,
        TreeChoice(K_DEFAULT_TYPE.value, distributed=distributed, toolchain=cfg.toolchain))
    if build_dir is None:
        return 1

    exe = discovery.match_by_name(build_dir, target)
    if exe is None:
        console.error(f"'{target}' is not built. Run `sa build` first.")
        return 1

    env = _run_env(tools, cfg, build_dir)
    console.info(f"Executing: {exe.name}")
    console.console.print(f"[muted]{exe}[/muted]")
    return tools.runner.run([str(exe), *app_args], root, env)


@dataclass(frozen=True)
class CleanTarget:
    """What the shared `clean` command acts on: the checkout, where it prints, driver and toolchain."""

    root: Path
    console: ServiceConsole
    driver: CMakeDriver
    toolchain: str


def clean_target(tools: Toolbox) -> CleanTarget:
    """Returns the checkout `sa` runs in, with the console, the driver and the toolchain of *tools*."""
    return CleanTarget(find_project_root(), tools.console, tools.driver,
                       tools.load_config().toolchain)


def doxygen(tools: Toolbox) -> int:
    """Builds the API reference from .config/doxygen/Doxyfile into build/docs/api-site."""
    tools.console.header("Doxygen Generation")
    root = find_project_root()
    cfg = tools.load_config()
    build_dir = _build_root(root)
    env = tools.load_build_env(cfg, build_dir)
    (build_dir / "docs").mkdir(parents=True, exist_ok=True)
    return tools.driver.doxygen(cfg, root / ".config" / "doxygen" / "Doxyfile", root, env)
