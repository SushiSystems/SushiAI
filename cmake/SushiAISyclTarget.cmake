# SushiAISyclTarget.cmake
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The SYCL policy of SushiAI's targets, in one place. A translation unit is compiled for the
# device only when it instantiates a kernel, and its module or test program names it in
# DEVICE_SOURCES. Every other unit is compiled for the host alone and finds the SYCL headers through
# SushiBLAS::sushiblas. How the SYCL toolchain does both is SushiCore's sushi_sycl_target();
# SushiBLAS's package holds the devices and the options its own kernels took, and SushiAI's take the
# same.
# the compile time plan in the version history holds the measurements behind the split.
#
# The file name carries the SushiAI prefix so that it cannot collide with another repository's
# SyclTarget.cmake.

# sushiai_apply_sycl(<target> [DEVICE_SOURCES <src>...] [DEVICE_LINK])
#   Applies the SYCL policy to <target>. DEVICE_SOURCES compile for the devices, and with them, or
#   with DEVICE_LINK, a program or a shared library links device code; an object or a static library
#   hands that to what links it. A target with neither runs no device pass.
function(sushiai_apply_sycl target)
    cmake_parse_arguments(ARG "DEVICE_LINK" "" "DEVICE_SOURCES" ${ARGN})
    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "sushiai_apply_sycl(${target}): unexpected argument(s) '${ARG_UNPARSED_ARGUMENTS}'.")
    endif()
    if(ARG_DEVICE_SOURCES)
        set(units DEVICE_SOURCES ${ARG_DEVICE_SOURCES})
    elseif(ARG_DEVICE_LINK)
        set(units DEVICE_LINK)
    else()
        set(units HOST_HEADERS)
    endif()
    # Read by a toolchain that takes its devices from a variable; the others get them as options.
    if(SushiBLAS_SYCL_TARGETS)
        set(SUSHI_SYCL_TARGETS "${SushiBLAS_SYCL_TARGETS}")
    endif()
    sushi_sycl_target(${target} ${units} OPTIONS_OF SushiBLAS::device_code)
endfunction()
