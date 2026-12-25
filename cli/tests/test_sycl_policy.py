# test_sycl_policy.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests cmake/SushiAISyclTarget.cmake by configuring three targets on each SYCL toolchain.

What the project records and why no compiler runs is in cli/tests/README.md.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from sushicore.cmake_modules import K_CMAKE_MODULES

pytestmark = pytest.mark.medium

K_POLICY = Path(__file__).resolve().parents[2] / "cmake"
K_COMPILERS = {"intel-llvm": "clang++", "sushisycl": "clang++", "oneapi": "icpx",
               "adaptivecpp": "acpp"}
#: The options SushiBLAS's package carries on a toolchain with DPC++'s driver.
K_DEVICE_OPTIONS = "-fsycl;-fsycl-targets=nvidia_gpu_sm_86"
K_DPCPP = ("intel-llvm", "oneapi")

#: Seconds one configure may take.
K_CONFIGURE_SECONDS = 9

#: The packages of the toolchains; add_sycl_to_target() keeps the target, the sources and the devices.
K_RECORD = """
function(add_sycl_to_target)
    cmake_parse_arguments(ARG "" "TARGET" "SOURCES" ${ARGN})
    set_property(GLOBAL PROPERTY "CALL_${ARG_TARGET}" "called;${ARG_SOURCES}")
    set_property(GLOBAL PROPERTY "DEVICES_${ARG_TARGET}" "${SUSHISYCL_TARGETS}")
endfunction()
"""
K_PACKAGES = {
    "AdaptiveCpp": K_RECORD,
    "IntelSYCL": K_RECORD + "add_library(IntelSYCL::SYCL_CXX INTERFACE IMPORTED)\n",
    "SushiSYCL": K_RECORD + ("add_library(SushiSYCL::SushiSYCL SHARED IMPORTED)\n"
                             "add_executable(SushiSYCL::Compiler IMPORTED)\n"),
}

#: The device library, a test program with a kernel and a program without one.
K_PROJECT = """
set(SUSHI_SYCL_PACKAGE_DEVICES nvidia_gpu_sm_86)
sushi_sycl_load_package()
add_library(SushiBLAS::device_code INTERFACE IMPORTED)
if(NOT "{options}" STREQUAL "")
    set_target_properties(SushiBLAS::device_code PROPERTIES
        INTERFACE_COMPILE_OPTIONS "{options}" INTERFACE_LINK_OPTIONS "{options}")
endif()
include(SushiAISyclTarget)

add_library(library SHARED main.cpp)
sushiai_apply_sycl(library DEVICE_LINK)
add_library(kernels OBJECT main.cpp kernel.cpp)
sushiai_apply_sycl(kernels DEVICE_SOURCES kernel.cpp)
add_executable(host main.cpp)
sushiai_apply_sycl(host DEVICE_SOURCES)

function(report name)
    message(STATUS "REPORT ${{name}}=${{ARGN}}")
endfunction()
foreach(target IN ITEMS library kernels host)
    get_property(call GLOBAL PROPERTY "CALL_${{target}}")
    get_property(devices GLOBAL PROPERTY "DEVICES_${{target}}")
    get_target_property(link ${{target}} LINK_OPTIONS)
    get_target_property(handed ${{target}} INTERFACE_LINK_OPTIONS)
    report(call.${{target}} ${{call}})
    report(devices.${{target}} ${{devices}})
    report(link.${{target}} ${{link}})
    report(handed.${{target}} "${{handed}}")
endforeach()
get_source_file_property(kernel kernel.cpp TARGET_DIRECTORY kernels COMPILE_OPTIONS)
report(kernel ${{kernel}})
"""


class PolicyProject:
    """A project of three targets configured under the policy with one toolchain."""

    def __init__(self, folder: Path) -> None:
        """Writes the packages, a compiler's files and the sources into *folder*."""
        self._folder = folder
        for name, text in K_PACKAGES.items():
            package = folder / "prefix" / "lib" / "cmake" / name
            package.mkdir(parents=True)
            (package / f"{name}Config.cmake").write_text(text, encoding="utf-8")
        library = "sycl.lib" if sys.platform == "win32" else "libsycl.so"
        for path in ("compiler/include/sycl/sycl.hpp", f"compiler/lib/{library}", "main.cpp",
                     "kernel.cpp"):
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text("", encoding="utf-8")

    def report(self, toolchain: str, **cache: str) -> dict[str, str]:
        """Configures the project on *toolchain* and returns what it reported, by name.

        The project enables no language, so CMake generates nothing and the exit code says nothing.
        An unset property is an empty text.
        """
        cmake = shutil.which("cmake")
        if cmake is None:
            pytest.skip("no cmake on PATH")
        options = K_DEVICE_OPTIONS if toolchain in K_DPCPP else ""
        (self._folder / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.29)\n"
            f'list(APPEND CMAKE_MODULE_PATH "{K_POLICY.as_posix()}" "{K_CMAKE_MODULES.as_posix()}")\n'
            "include(SushiBuild)\nsushi_sycl_select_toolchain()\nproject(policy NONE)\n"
            + K_PROJECT.format(options=options), encoding="utf-8")
        compiler = self._folder / "compiler" / "bin" / K_COMPILERS[toolchain]
        entries = {"CMAKE_PREFIX_PATH": (self._folder / "prefix").as_posix(),
                   "CMAKE_CXX_COMPILER": compiler.as_posix(), "SUSHI_SYCL_TOOLCHAIN": toolchain,
                   **cache}
        # A generator that asks nothing of the machine; without one Windows searches Visual Studio.
        result = subprocess.run(
            [cmake, "-S", str(self._folder), "-B", str(self._folder / "build"),
             "-G", "Unix Makefiles", f"-DCMAKE_MAKE_PROGRAM={Path(cmake).as_posix()}",
             *(f"-D{name}={value}" for name, value in entries.items())],
            capture_output=True, text=True, check=False, timeout=K_CONFIGURE_SECONDS)
        lines = [line.split("REPORT ", 1)[1].partition("=") for line in result.stdout.splitlines()
                 if "REPORT " in line]
        assert lines, result.stderr
        return {name: "" if value.endswith("NOTFOUND") else value for name, _, value in lines}


@pytest.fixture
def project(tmp_path: Path) -> PolicyProject:
    """Returns the project in a temporary folder."""
    return PolicyProject(tmp_path)


def test_intel_llvm_gives_the_kernel_unit_alone_the_options_of_sushiblas(project):
    """The other unit of its target and a target without a kernel compile for the host."""
    values = project.report("intel-llvm")

    assert values["kernel"] == K_DEVICE_OPTIONS
    assert values["link.library"] == K_DEVICE_OPTIONS
    assert K_DEVICE_OPTIONS in values["handed.kernels"]
    assert values["link.host"] == ""


def test_sushisycl_compiles_the_kernel_unit_alone_and_links_no_device_code(project):
    """Its objects are finished, so neither the library nor the program gets a link option."""
    values = project.report("sushisycl")

    assert values["call.kernels"] == "called;kernel.cpp"
    assert (values["call.library"], values["call.host"]) == ("", "")
    assert (values["link.library"], values["handed.kernels"]) == ("", "")


def test_oneapi_compiles_a_target_with_kernels_whole_and_leaves_the_others(project):
    """Its package gives the device pass to whole targets."""
    values = project.report("oneapi")

    assert values["call.kernels"].startswith("called")
    assert (values["call.host"], values["link.host"]) == ("", "")


def test_adaptivecpp_compiles_every_target_with_its_driver(project):
    """All units of a program then see one set of devices."""
    values = project.report("adaptivecpp")

    assert [bool(values[f"call.{name}"]) for name in ("library", "kernels", "host")] == [True] * 3


@pytest.mark.parametrize("devices, compiled", [
    ("", "nvidia_gpu_sm_86"), ("nvidia_gpu_sm_89;spir64", "nvidia_gpu_sm_89;spir64;host"),
])
def test_kernels_compile_for_the_devices_sushiblas_was_built_for(project, devices, compiled):
    """Its package names them when they are other than SushiRuntime's."""
    values = project.report("sushisycl", SushiBLAS_SYCL_TARGETS=devices)

    assert values["devices.kernels"] == compiled
