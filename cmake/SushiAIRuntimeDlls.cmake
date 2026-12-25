# SushiAIRuntimeDlls.cmake
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The DLLs that stand beside SushiAI's programs on Windows.

# sushiai_stage_runtime(<program> [TARGETS <library>...] [FILES <dll>...])
#   Has the DLLs <program> loads copied into its folder before it links: those of SushiAI's device
#   library, SushiBLAS, SushiRuntime, SushiLog and each <library>, and each <dll>. The programs of
#   a folder share one copy step. A copy after each link races in a parallel build, where one
#   program writes a DLL that a step of another one reads. Does nothing outside Windows.
function(sushiai_stage_runtime program)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "TARGETS;FILES")
    if(NOT WIN32)
        return()
    endif()
    get_target_property(folder ${program} BINARY_DIR)
    cmake_path(RELATIVE_PATH folder BASE_DIRECTORY "${PROJECT_BINARY_DIR}" OUTPUT_VARIABLE name)
    string(MAKE_C_IDENTIFIER "sushiai_runtime_dlls_${name}" step)
    if(NOT TARGET ${step})
        set(dlls "$<GENEX_EVAL:$<TARGET_PROPERTY:${step},SUSHIAI_DLLS>>")
        add_custom_target(${step}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<REMOVE_DUPLICATES:${dlls}>" "${folder}"
            COMMENT "Copying the DLLs the programs in ${name} load"
            COMMAND_EXPAND_LISTS
            VERBATIM)
    endif()
    foreach(library sushiai_device SushiBLAS::sushiblas SushiRuntime::shared_library
            SushiLog::SushiLog ${ARG_TARGETS})
        set_property(TARGET ${step} APPEND PROPERTY SUSHIAI_DLLS "$<TARGET_FILE:${library}>")
        add_dependencies(${step} ${library})
    endforeach()
    set_property(TARGET ${step} APPEND PROPERTY SUSHIAI_DLLS ${ARG_FILES})
    add_dependencies(${program} ${step})
endfunction()
