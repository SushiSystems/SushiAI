# SushiAIConsumerRuntime.cmake
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# A consumer of the C API takes the SushiAI package alone and resolves none of the packages
# SushiAI was compiled against, so under SA_INSTALL_RUNTIME the prefix carries them.

# Installs sushiai_import, the shared libraries it and sushiai_vision_c load, and the model file
# and name map of each model the importer can convert, as share/sushiai/models/<name>/.
function(sushiai_install_consumer_runtime)
    if(WIN32)
        set(pattern "*.dll")
        set(destination "${CMAKE_INSTALL_BINDIR}")
    else()
        set(pattern "*.so*")
        set(destination "${CMAKE_INSTALL_LIBDIR}")
    endif()

    # Each folder is taken whole: the SYCL runtime, its adapters and hwloc ship beside
    # SushiRuntime's library, and vcpkg puts the image codecs beside sushiai_vision_c as it links.
    set(owners SushiLog::SushiLog SushiRuntime::shared_library SushiBLAS::sushiblas)
    if(SA_ENABLE_PROFILER)
        list(APPEND owners SushiProfiler::SushiProfiler)
    endif()
    if(WIN32 AND TARGET sushiai_vision_c)
        list(APPEND owners sushiai_vision_c)
    endif()
    set(globs "")
    foreach(owner IN LISTS owners)
        string(APPEND globs " \"$<TARGET_FILE_DIR:${owner}>/${pattern}\"")
    endforeach()
    install(CODE "
        file(GLOB sushiai_runtime_files ${globs})
        file(INSTALL DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${destination}\"
            TYPE SHARED_LIBRARY FILES \${sushiai_runtime_files})")

    if(TARGET sushiai_import)
        set_target_properties(sushiai_import PROPERTIES
            INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
        install(TARGETS sushiai_import RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    endif()
    if(TARGET sushiai_vision_c)
        set_target_properties(sushiai_vision_c PROPERTIES INSTALL_RPATH "$ORIGIN")
    endif()

    file(GLOB maps CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/applications/examples/*/map.json")
    foreach(map IN LISTS maps)
        get_filename_component(folder "${map}" DIRECTORY)
        get_filename_component(model "${folder}" NAME)
        install(FILES "${folder}/model.json" "${map}"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/sushiai/models/${model}")
    endforeach()
endfunction()
