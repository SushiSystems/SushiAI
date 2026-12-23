# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module data; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER data
    SOURCES
        compile_batch_transform.cpp
        compile_index_sampler.cpp
        compile_input.cpp
        compile_roles.cpp
        test_batch_allocator.cpp
        test_batch_gate.cpp
        test_batch_transform_config.cpp
        test_cutmix_transform.cpp
        test_random_erasing_transform.cpp
        test_teacher_view_transform.cpp
        test_dataset.cpp
        test_dataset_audit.cpp
        test_dataset_registry.cpp
        test_dataset_wrappers.cpp
        test_epoch.cpp
        test_epoch_permutation.cpp
        test_in_memory_dataset.cpp
        test_in_memory_epoch_aware.cpp
        test_materialised_dataset.cpp
        test_mixture_dataset.cpp
        test_mixup_transform.cpp
        test_repeated_sampler.cpp
        test_sampler_config.cpp
        test_switch_transform.cpp
        test_target.cpp
        test_threaded_loader.cpp
        test_transformed_dataset.cpp
        test_weighted_sampler.cpp
    DEPENDS
        failure_expectations
        model_text
        tensor_values)
