# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# data: the dataset interface, the synthetic datasets and their registry.

# The loader runs readers on threads of the standard library.
find_package(Threads REQUIRED)

sushiai_add_module(NAME data TIER core
    SOURCES
        source/batch_transform_config.cpp
        source/cutmix_transform.cpp
        source/random_erasing_transform.cpp
        source/teacher_view_transform.cpp
        source/dataset.cpp
        source/dataset_audit.cpp
        source/dataset_registry.cpp
        source/dataset_wrappers.cpp
        source/epoch.cpp
        source/epoch_permutation.cpp
        source/materialised_dataset.cpp
        source/mix_rows.cpp
        source/mixture_dataset.cpp
        source/mixup_transform.cpp
        source/repeated_sampler.cpp
        source/sampler_config.cpp
        source/section_numbers.cpp
        source/stream.cpp
        source/switch_transform.cpp
        source/threaded_loader.cpp
        source/transformed_dataset.cpp
        source/weighted_sampler.cpp
    PUBLIC_DEPENDS config dtype failure shape
    PRIVATE_DEPENDS allocation execution hash seam
    EXTERNAL_PUBLIC Threads::Threads SushiRuntime::core)
