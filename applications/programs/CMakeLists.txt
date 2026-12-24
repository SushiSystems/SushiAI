# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# sushiai_train, sushiai_inference, sushiai_import, sushiai_export, sushiai_prune,
# sushiai_quantize and, in a distributed build, sushiai_worker.
# The domains a program registers and whether it trains on a cluster are
# chosen here, at link time; no source holds an #if.

if(SA_BUILD_VISION)
    set(SUSHIAI_PROGRAM_DOMAINS source/domains_vision.cpp source/image_input.cpp
        source/detection_report.cpp source/detection_reports.cpp source/host_readback.cpp
        source/vision_views.cpp
        source/anchor_training_run.cpp source/free_training_run.cpp
        source/yolox_training_run.cpp
        source/detection_run.cpp source/detection_validation_pass.cpp
        source/multi_scale_family.cpp source/staged_family.cpp)
else()
    set(SUSHIAI_PROGRAM_DOMAINS source/domains_vision_none.cpp source/image_input_none.cpp)
endif()
if(SA_BUILD_LANGUAGE)
    list(APPEND SUSHIAI_PROGRAM_DOMAINS source/domains_language.cpp)
else()
    list(APPEND SUSHIAI_PROGRAM_DOMAINS source/domains_language_none.cpp)
endif()

# A distributed build trains a spec's cluster section; any other build refuses
# it and names the flag that builds it.
if(SA_ENABLE_DISTRIBUTED)
    set(SUSHIAI_PROGRAM_CLUSTER
        source/cluster_training.cpp source/cluster_run.cpp source/master_cluster.cpp
        source/served_kernel.cpp source/training_replica_model.cpp
        source/replica_tensors.cpp source/worker_arguments.cpp source/worker_join_options.cpp
        source/replica_fallback_warning.cpp source/training_cluster_section.cpp)
else()
    set(SUSHIAI_PROGRAM_CLUSTER source/cluster_training_none.cpp)
endif()

# A profiler build opens a SushiProfiler session for --profile; any other build refuses the flag.
if(SA_ENABLE_PROFILER)
    set(SUSHIAI_PROGRAM_PROFILE source/profile_session.cpp)
else()
    set(SUSHIAI_PROGRAM_PROFILE source/profile_session_none.cpp)
endif()

# The flag reader is its own library, so the tokenizer links it without the registries.
add_library(sushiai_command_line STATIC source/command_line.cpp)
target_include_directories(sushiai_command_line PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/source")
target_link_libraries(sushiai_command_line PUBLIC sushiai)
sushiai_apply_build_policy(sushiai_command_line)

# What the programs share: the registries and the runs and reports they name.
set(SUSHIAI_PROGRAM_SHARED
    source/registries.cpp source/epoch_loop.cpp source/trainer_run.cpp source/training_run.cpp
    source/inference_run.cpp source/run_start.cpp source/training_setup.cpp
    source/omitted_entries.cpp
    source/graph_controls.cpp
    source/training_program.cpp source/inference_program.cpp source/classification_report.cpp
    source/run_preparation.cpp source/inference_preparation.cpp source/phased_training.cpp
    source/profile_arguments.cpp source/model_state_entries.cpp source/weights_import.cpp
    source/model_export.cpp source/weights_export.cpp source/checkpoint_mean.cpp
    source/adapter_merge.cpp
    source/teacher_build.cpp source/pruning_run.cpp
    source/quantization_setup.cpp source/quantize_run.cpp
    source/row_feed.cpp source/work_sharing_setting.cpp
    source/run_checkpoint_store.cpp source/run_lifecycle.cpp source/validation_pass.cpp
    source/objective_validation_pass.cpp
    source/signal_stop_request.cpp
    source/rate_find_program.cpp source/rate_find_request.cpp
    source/byte_text.cpp source/model_inspection.cpp source/fusion_summary.cpp
    source/run_footprint.cpp source/footprint_remedies.cpp source/inspect_request.cpp
    source/training_inspection.cpp source/run_header_text.cpp source/training_audit.cpp
    ${SUSHIAI_PROGRAM_PROFILE}
    ${SUSHIAI_PROGRAM_CLUSTER} ${SUSHIAI_PROGRAM_DOMAINS})

# The shared sources are compiled once, into a library the programs and the program tests link.
# The include folder and the libraries are public: the headers beside the sources name their types.
add_library(sushiai_program_shared STATIC ${SUSHIAI_PROGRAM_SHARED})
target_include_directories(sushiai_program_shared PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/source")
target_link_libraries(sushiai_program_shared PUBLIC sushiai sushiai_command_line)
# The programs mark periods and own the profiling session: profile.hpp, its generated settings and
# SushiProfiler, all private to the programs.
target_include_directories(sushiai_program_shared PRIVATE "${SA_PROFILE_GENERATED_INCLUDE}")
target_link_libraries(sushiai_program_shared PRIVATE ${SA_PROFILER_LINKS})
if(SA_BUILD_VISION)
    target_link_libraries(sushiai_program_shared PUBLIC sushiai_vision)
endif()
if(SA_BUILD_LANGUAGE)
    target_link_libraries(sushiai_program_shared PUBLIC sushiai_language)
endif()
sushiai_apply_build_policy(sushiai_program_shared)

# A consumer package builds the importer alone; the other programs come with the applications.
set(SUSHIAI_PROGRAMS import)
if(SA_BUILD_APPLICATIONS)
    list(APPEND SUSHIAI_PROGRAMS train inference export average lr_find inspect audit prune quantize)
endif()
set(SUSHIAI_PROGRAM_TARGETS "")
foreach(program IN LISTS SUSHIAI_PROGRAMS)
    add_executable(sushiai_${program} source/${program}.cpp)
    target_link_libraries(sushiai_${program} PRIVATE sushiai_program_shared)
    list(APPEND SUSHIAI_PROGRAM_TARGETS sushiai_${program})
endforeach()

# The worker serves a cluster's replicas, so only a distributed build has one.
if(SA_BUILD_APPLICATIONS AND SA_ENABLE_DISTRIBUTED)
    add_executable(sushiai_worker source/sushiai_worker.cpp)
    target_link_libraries(sushiai_worker PRIVATE sushiai_program_shared)
    list(APPEND SUSHIAI_PROGRAM_TARGETS sushiai_worker)
endif()

# The tokenizer uses no registry, so it takes none of the shared sources.
if(SA_BUILD_APPLICATIONS AND SA_BUILD_LANGUAGE)
    add_executable(sushiai_tokenize source/tokenize.cpp)
    target_link_libraries(sushiai_tokenize PRIVATE sushiai_command_line)
    list(APPEND SUSHIAI_PROGRAM_TARGETS sushiai_tokenize)
endif()

foreach(target IN LISTS SUSHIAI_PROGRAM_TARGETS)
    target_link_libraries(${target} PRIVATE sushiai)
    if(SA_BUILD_VISION)
        target_link_libraries(${target} PRIVATE sushiai_vision)
    endif()
    if(SA_BUILD_LANGUAGE)
        target_link_libraries(${target} PRIVATE sushiai_language)
    endif()
    sushiai_apply_build_policy(${target})
    if(WIN32)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:sushiai_device>"
                "$<TARGET_FILE:SushiBLAS::sushiblas>"
                "$<TARGET_FILE:SushiRuntime::shared_library>"
                "$<TARGET_FILE:SushiLog::SushiLog>"
                $<TARGET_FILE_DIR:${target}>
            COMMENT "Copying the runtime, device, BLAS and log DLLs beside ${target}..."
        )
    endif()
endforeach()
