# SushiAIInstallRuntimeLibraries.cmake
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# Runs at install time, with the SUSHIAI_RUNTIME_* variables SushiAIConsumerRuntime.cmake sets.
# Installs every shared library in SUSHIAI_RUNTIME_FOLDERS and, on Windows, each library those
# import from the compiler's folder: the CUDA adapter of the SYCL runtime imports UMF.dll, and
# without it the adapter does not load and the GPU is not seen.

set(destination "${CMAKE_INSTALL_PREFIX}/${SUSHIAI_RUNTIME_DESTINATION}")
set(files "")
foreach(folder IN LISTS SUSHIAI_RUNTIME_FOLDERS)
    file(GLOB found "${folder}/${SUSHIAI_RUNTIME_PATTERN}")
    list(APPEND files ${found})
endforeach()
file(INSTALL DESTINATION "${destination}" TYPE SHARED_LIBRARY FILES ${files})

if(CMAKE_HOST_WIN32)
    file(GET_RUNTIME_DEPENDENCIES
        LIBRARIES ${files}
        DIRECTORIES ${SUSHIAI_RUNTIME_FOLDERS} "${SUSHIAI_COMPILER_FOLDER}"
        RESOLVED_DEPENDENCIES_VAR resolved
        UNRESOLVED_DEPENDENCIES_VAR unresolved
        CONFLICTING_DEPENDENCIES_PREFIX conflicting
        PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-")
    string(TOLOWER "${SUSHIAI_COMPILER_FOLDER}" compiler_folder)
    foreach(dependency IN LISTS resolved)
        get_filename_component(folder "${dependency}" DIRECTORY)
        file(TO_CMAKE_PATH "${folder}" folder)
        string(TOLOWER "${folder}" folder)
        if(folder STREQUAL compiler_folder)
            file(INSTALL DESTINATION "${destination}" TYPE SHARED_LIBRARY FILES "${dependency}")
        endif()
    endforeach()
endif()
