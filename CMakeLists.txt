# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

cmake_minimum_required(VERSION 3.29)

# SushiAI runs on SushiRuntime and draws all of its compute from SushiBLAS; it calls no SYCL
# directly. SushiBuild and sushi_toolchain_bootstrap() run before project() to set the toolchain
# file and the default SYCL compiler ahead of the compiler probe; the Sushi packages, the SYCL
# target policy and the package files come after. Each stage is a file under cmake/.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Put the sushicore package's cmake/ folder on CMAKE_MODULE_PATH when the caller did not
# pass it (for example a direct cmake --preset run outside `sa build`).
function(sushiai_find_sushicore_modules)
    foreach(folder IN LISTS CMAKE_MODULE_PATH)
        if(EXISTS "${folder}/SushiBuild.cmake")
            return()
        endif()
    endforeach()
    find_package(Python 3.11 QUIET COMPONENTS Interpreter)
    if(NOT Python_Interpreter_FOUND)
        message(FATAL_ERROR
            "include(SushiBuild) needs the sushicore package, and no Python 3.11 interpreter "
            "was found to ask for its cmake folder.")
    endif()
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
                "import sushicore.cmake_modules as m; print(m.K_CMAKE_MODULES.as_posix())"
        OUTPUT_VARIABLE folder
        ERROR_VARIABLE error
        RESULT_VARIABLE result
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT result EQUAL 0 OR NOT EXISTS "${folder}/SushiBuild.cmake")
        message(FATAL_ERROR
            "${Python_EXECUTABLE} has no sushicore package with SushiBuild.cmake; "
            "install the CLI with pip install -e ./cli. ${error}")
    endif()
    message(STATUS "Found the sushicore CMake modules: ${folder}")
    set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${folder}" PARENT_SCOPE)
endfunction()

sushiai_find_sushicore_modules()
include(SushiBuild)
sushi_vcpkg_disable_applocal()

# --- Pre-project: toolchain shaping -------------------------------------------
sushi_toolchain_bootstrap()

project(SushiAI VERSION 0.6.0 LANGUAGES CXX)

# LLD linker, Debug line tables, C runtime and imported-package mapping come before the first
# find_package, which reads CMAKE_MAP_IMPORTED_CONFIG_DEBUG when creating imported targets.
sushi_build_policy()
sushi_pin_abi()

# --- Post-project: Sushi libraries as packages --------------------------------
# The CLI builds or reuses a package of each library and passes <Package>_DIR; nothing is built
# from another repository in this tree. See cmake/Log.cmake, Profiler.cmake, Runtime.cmake and
# BLAS.cmake.
include(Log)      # SushiLog_DIR from the CLI -> SushiLog::SushiLog
include(Profiler) # SA_ENABLE_PROFILER, SA_PROFILE_LEVEL -> SushiProfiler::SushiProfiler
# Training over several machines needs the distributed layers of the runtime and of SushiBLAS too.
# The distribution module's target carries SA_DISTRIBUTED to whatever links it.
option(SA_ENABLE_DISTRIBUTED "Build modules/core/distribution/, training over several machines" OFF)
option(SA_ANY_MACHINE "Build for machines nobody has seen; `sa build --runs-on any-machine` sets it" OFF)
include(Runtime)  # SushiRuntime_DIR from the CLI -> SushiRuntime::SushiRuntime
include(BLAS)     # SushiBLAS_DIR from the CLI -> SushiBLAS::sushiblas
# The packages above are found here, so only this directory may make their targets visible to
# modules/, tests/ and applications/.
include(SushiAIPackages)
sushiai_share_package_targets()
sushiai_require_distributed_packages()
sushiai_require_packages_for_any_machine()
include(SushiAISyclTarget)  # sushiai_apply_sycl() helper
include(SushiAIRuntimeDlls) # sushiai_stage_runtime() helper

# Compile policy. SushiAIBuildPolicy composes the warning, architecture, and
# sanitizer targets and exposes sushiai_apply_build_policy(<target>), which
# every target in the tree calls - see cmake/SushiAIBuildPolicy.cmake.
include(SushiAIBuildPolicy)

# --- Options ---
# Cache options are named SA_*, like the SB_* and SR_* options of SushiBLAS and SushiRuntime; the
# sushiai_ prefix of CONTRIBUTING.md covers CMake functions and targets.
#
# SA_BUILD_TESTS is ON because `sa test` needs a test binary; a consumer that pulls this tree in
# with add_subdirectory turns it off to skip the suite.
option(SA_BUILD_TESTS "Build the SushiAI test suite" ON)
option(SA_BUILD_APPLICATIONS "Build the SushiAI CLI programs and examples" ON)
option(SA_BUILD_IMPORTER "Build sushiai_import, which a consumer package ships" ${SA_BUILD_APPLICATIONS})
option(SA_INSTALL_RUNTIME "Install sushiai_import, the model files it reads and the shared libraries SushiAI loads" OFF)

# A domain is built when SushiAI is the top-level project and left out when a consumer pulls the
# tree in with add_subdirectory; a consumer that wants the domain sets the option.
include(SushiAIProject)
sushiai_is_top_level(SA_IS_TOP_LEVEL)

option(SA_BUILD_VISION "Build the vision domain, SushiAI::vision" ${SA_IS_TOP_LEVEL})
option(SA_BUILD_LANGUAGE "Build the language domain, SushiAI::language" ${SA_IS_TOP_LEVEL})

# --- Configuration ---
# C++17, matching SushiBLAS and SushiRuntime. The whole stack has to agree on
# one standard because `SushiRuntime::span` selects between std::span and
# SushiRuntime's own shim on __cplusplus, and that choice reaches the compiled
# ABI: SushiAI at C++20 over siblings at C++17 put the two halves of one build
# on opposite sides of that branch. See the architecture document in the version history §1.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- Install layout and package location ---
include(GNUInstallDirs)
set(SA_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/SushiAI"
    CACHE STRING "Where the SushiAI CMake package files are installed")

# The version header and project() state the version twice; a mismatch stops the configure.
sushiai_check_version_header()

# --- Subdirectories ---
add_subdirectory(modules)
if(SA_BUILD_APPLICATIONS OR SA_BUILD_IMPORTER)
    add_subdirectory(applications)
endif()
if(SA_INSTALL_RUNTIME)
    include(SushiAIConsumerRuntime)
    sushiai_install_consumer_runtime()
endif()

# --- Package files ---
include(CMakePackageConfigHelpers)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SushiAIConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/SushiAIConfig.cmake"
    INSTALL_DESTINATION "${SA_INSTALL_CMAKEDIR}"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SushiAIConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/SushiAIConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/SushiAIConfigVersion.cmake"
    DESTINATION "${SA_INSTALL_CMAKEDIR}"
)

# --- Testing ---
sushiai_add_test_tree()

# Single-pass vcpkg runtime deployment for Windows binaries in this build tree.
sushi_vcpkg_deploy_runtime()
