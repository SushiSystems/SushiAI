# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# optim: the optimizers, the loss scaler and the scalars a step reads.

sushiai_add_module(NAME optim TIER core
    SOURCES
        source/adamw.cpp
        source/adaptive_gradient_clip.cpp
        source/adopt.cpp
        source/agreement_mask.cpp
        source/clip_by_block_rms.cpp
        source/clip_by_global_norm.cpp
        source/clip_by_value.cpp
        source/composite_evaluation_weights.cpp
        source/composite_optimizer.cpp
        source/cosine_restarts_schedule.cpp
        source/cosine_restarts_schedule_section.cpp
        source/cosine_schedule.cpp
        source/cosine_schedule_section.cpp
        source/gradient_accumulator.cpp
        source/gradient_centralization.cpp
        source/gradient_clip.cpp
        source/gradient_transform_chain.cpp
        source/gradient_transform_registry.cpp
        source/inverse_sqrt_schedule.cpp
        source/inverse_sqrt_schedule_section.cpp
        source/linear_schedule.cpp
        source/linear_schedule_section.cpp
        source/lamb.cpp
        source/lion.cpp
        source/loss_scale_section.cpp
        source/loss_scaler.cpp
        source/muon.cpp
        source/muon_direction.cpp
        source/musgd.cpp
        source/name_pattern.cpp
        source/newton_schulz.cpp
        source/one_cycle_schedule.cpp
        source/one_cycle_schedule_section.cpp
        source/optimizer.cpp
        source/optimizer_registry.cpp
        source/orthogonalizer.cpp
        source/parameter_group.cpp
        source/parameter_slot.cpp
        source/rate_schedule_section.cpp
        source/run_schedule.cpp
        source/run_state.cpp
        source/schedule_free_adamw.cpp
        source/schedule_free_average.cpp
        source/schedule_free_sgd.cpp
        source/sgd.cpp
        source/sharpness_perturbation.cpp
        source/sharpness_section.cpp
        source/slot_router.cpp
        source/step_scalars.cpp
        source/step_schedule.cpp
        source/step_schedule_section.cpp
        source/unit_layout.cpp
        source/weight_ema.cpp
        source/weight_ema_section.cpp
        source/wsd_schedule.cpp
        source/wsd_schedule_section.cpp
        source/zero_non_finite.cpp
    PUBLIC_DEPENDS config dtype failure graph shape
    PRIVATE_DEPENDS allocation device_kernels execution hash ops seam
    EXTERNAL_PUBLIC SushiRuntime::core
    EXTERNAL_PRIVATE_LINKS SushiLog::text)
