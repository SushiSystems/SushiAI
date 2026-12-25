# SushiAISyclTarget.cmake
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The SYCL policy of SushiAI's targets, in one place. A translation unit is compiled for the
# device only when it instantiates a kernel, and its module or test program names it in
# DEVICE_SOURCES. Every other unit is compiled for the host alone. SushiBLAS publishes the rest:
# linking SushiBLAS::sushiblas gives a unit the SYCL headers and gives a link the device options,
# and SushiBLAS::device_code holds the compile options of a unit that instantiates a kernel.
# docs/agent/2026_10_26_COMPILE_TIME/PLAN.md holds the measurements behind the split.
#
# SushiRuntime_SYCL_TOOLCHAIN comes from the installed SushiRuntime package. The file name carries
# the SushiAI prefix so that it cannot collide with another repository's SyclTarget.cmake.

# SA_SYCL_PER_SOURCE: whether device compilation can be given to single sources. It can on the
# intel-llvm toolchain, where -fsycl is a per-unit option and SushiBLAS publishes its device
# options apart. Elsewhere add_sycl_to_target() works on whole targets, and every unit takes the
# device pass.
if(SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm" AND TARGET SushiBLAS::device_code)
    set(SA_SYCL_PER_SOURCE ON)
else()
    set(SA_SYCL_PER_SOURCE OFF)
    message(STATUS "SushiAI: every unit takes the device pass (toolchain='${SushiRuntime_SYCL_TOOLCHAIN}')")
endif()

# sushiai_device_link is retained as an empty INTERFACE target for compatibility; device link
# options are applied privately ONLY to sushiai_device and executables with DEVICE_SOURCES or
# DEVICE_LINK, never globally to host-only targets.
add_library(sushiai_device_link INTERFACE)

# The device optimisation of a device unit, -O3 in every build type.
set(K_SUSHIAI_DEVICE_OPTIMISATION "SHELL:-Xarch_device -O3")

# sushiai_take_device_options(<target>)
#   Compiles every unit of <target> with the options of SushiBLAS::device_code, and links <target>
#   with them when it is a program or a shared library. SushiBLAS publishes the options for Intel
#   oneAPI as well as for intel-llvm; without them <target> keeps what it has.
function(sushiai_take_device_options target)
    if(NOT TARGET SushiBLAS::device_code)
        return()
    endif()
    get_target_property(type ${target} TYPE)
    get_target_property(device_compile SushiBLAS::device_code INTERFACE_COMPILE_OPTIONS)
    get_target_property(device_link SushiBLAS::device_code INTERFACE_LINK_OPTIONS)
    if(device_compile)
        target_compile_options(${target} PRIVATE ${device_compile})
    endif()
    if(device_link AND type MATCHES "^(EXECUTABLE|SHARED_LIBRARY)$")
        target_link_options(${target} PRIVATE ${device_link})
    endif()
endfunction()

# sushiai_apply_sycl(<target> [DEVICE_SOURCES <src>...] [DEVICE_LINK])
#   Applies the SYCL policy to <target>. On intel-llvm (SA_SYCL_PER_SOURCE):
#     - DEVICE_SOURCES compiles only those sources with SushiBLAS::device_code's compile options.
#     - Executables and shared libraries receive SushiBLAS::device_code's link options PRIVATE
#       only when DEVICE_SOURCES or DEVICE_LINK is given; pure-host executables take no -fsycl link.
#   Without per-source compilation every unit takes the device pass, -fsycl is PUBLIC, and the
#   options of SushiBLAS::device_code hold for the whole target.
function(sushiai_apply_sycl target)
    cmake_parse_arguments(ARG "DEVICE_LINK" "" "DEVICE_SOURCES" ${ARGN})
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "sushiai_apply_sycl(${target}): unexpected argument(s) '${ARG_UNPARSED_ARGUMENTS}'.")
    endif()

    if(NOT SA_SYCL_PER_SOURCE)
        add_sycl_to_target(TARGET ${target})
        if(SushiRuntime_SYCL_TOOLCHAIN STREQUAL "intel-llvm")
            target_compile_options(${target} PUBLIC -fsycl)
            target_link_options(${target} PUBLIC -fsycl)
        endif()
        sushiai_take_device_options(${target})
        return()
    endif()

    if(ARG_DEVICE_SOURCES)
        get_target_property(device_compile SushiBLAS::device_code INTERFACE_COMPILE_OPTIONS)
        sushi_sycl_source_options(source_options ${device_compile} ${K_SUSHIAI_DEVICE_OPTIMISATION})
        add_sycl_to_target(TARGET ${target} SOURCES ${ARG_DEVICE_SOURCES})
        set_source_files_properties(${ARG_DEVICE_SOURCES}
            DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            PROPERTIES COMPILE_OPTIONS "${source_options}")
    endif()

    if(ARG_DEVICE_SOURCES OR ARG_DEVICE_LINK)
        get_target_property(type ${target} TYPE)
        if(type STREQUAL "EXECUTABLE" OR type STREQUAL "SHARED_LIBRARY")
            get_target_property(device_link SushiBLAS::device_code INTERFACE_LINK_OPTIONS)
            if(NOT device_link)
                sushi_sycl_device_options(_sa_unused device_link)
            endif()
            target_link_options(${target} PRIVATE ${device_link})
        endif()
    endif()
endfunction()
