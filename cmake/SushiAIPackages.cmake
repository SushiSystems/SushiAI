# SushiAIPackages.cmake
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# sushiai_share_package_targets()
#
# Makes every imported target found in the calling directory global, so modules/, tests/ and
# applications/ can link it. Only the directory that found a package may promote its targets.
function(sushiai_share_package_targets)
    get_property(package_targets DIRECTORY PROPERTY IMPORTED_TARGETS)
    foreach(package_target IN LISTS package_targets)
        get_target_property(package_target_global ${package_target} IMPORTED_GLOBAL)
        if(NOT package_target_global)
            set_target_properties(${package_target} PROPERTIES IMPORTED_GLOBAL TRUE)
        endif()
    endforeach()
endfunction()

# sushiai_require_distributed_packages()
#
# Stops the configure when SA_ENABLE_DISTRIBUTED is ON and the SushiRuntime or SushiBLAS package
# was built without its distributed layer.
function(sushiai_require_distributed_packages)
    if(SA_ENABLE_DISTRIBUTED AND NOT (SushiRuntime_DISTRIBUTED AND SushiBLAS_DISTRIBUTED))
        message(FATAL_ERROR
            "SA_ENABLE_DISTRIBUTED is ON, and the SushiRuntime package (${SushiRuntime_DIR}) or "
            "the SushiBLAS package (${SushiBLAS_DIR}) was built without its distributed layer. "
            "Run `sa build --distributed`, which builds both packages that way.")
    endif()
endfunction()

# sushiai_require_packages_for_any_machine()
#
# Stops the configure when SA_ANY_MACHINE is ON and the SushiBLAS package holds kernels for the
# devices of one machine. SushiAI's kernels compile for the devices of that package.
function(sushiai_require_packages_for_any_machine)
    if(SA_ANY_MACHINE AND NOT SushiBLAS_ANY_MACHINE)
        message(FATAL_ERROR
            "SA_ANY_MACHINE is ON, and the SushiBLAS package (${SushiBLAS_DIR}) was built for one "
            "machine. Run `sa build --runs-on any-machine`, which builds the packages that way.")
    endif()
endfunction()
