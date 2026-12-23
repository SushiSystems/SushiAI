# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module optim; see cmake/SushiAITestProgram.cmake.

sushiai_add_test_program(OWNER optim
    SOURCES
        compile_gradient_transform.cpp
        compile_step_scalars.cpp
        compile_gradient_reduction.cpp
        test_adaptive_gradient_clip.cpp
        test_adamw.cpp
        test_adopt.cpp
        test_agreement_mask.cpp
        test_apply_step_schedule.cpp
        test_clip_by_block_rms.cpp
        test_clip_by_global_norm.cpp
        test_clip_by_value.cpp
        test_composite_optimizer.cpp
        test_cosine_restarts_schedule.cpp
        test_cosine_restarts_schedule_section.cpp
        test_cosine_schedule.cpp
        test_cosine_schedule_section.cpp
        test_evaluation_weights.cpp
        test_gradient_accumulator.cpp
        test_gradient_centralization.cpp
        test_gradient_clip.cpp
        test_gradient_transform_chain.cpp
        test_gradient_transform_registry.cpp
        test_inverse_sqrt_schedule.cpp
        test_inverse_sqrt_schedule_section.cpp
        test_linear_schedule.cpp
        test_linear_schedule_section.cpp
        test_lamb.cpp
        test_lion.cpp
        test_schedule_free_adamw.cpp
        test_schedule_free_sgd.cpp
        test_loss_scale_section.cpp
        test_loss_scaler.cpp
        test_muon.cpp
        test_muon_direction.cpp
        test_musgd.cpp
        test_name_pattern.cpp
        test_newton_schulz.cpp
        test_one_cycle_schedule.cpp
        test_one_cycle_schedule_section.cpp
        test_optimizer.cpp
        test_optimizer_registry.cpp
        test_orthogonalizer.cpp
        test_parameter_group.cpp
        test_parameter_slot.cpp
        test_rate_schedule.cpp
        test_rate_schedule_registry.cpp
        test_rate_schedule_section.cpp
        test_run_schedule.cpp
        test_run_state.cpp
        test_run_state_keeper.cpp
        test_sgd.cpp
        test_sharpness_perturbation.cpp
        test_sharpness_section.cpp
        test_slot_router.cpp
        test_step_scalars.cpp
        test_unit_layout.cpp
        test_update_gate.cpp
        test_weight_ema.cpp
        test_weight_ema_section.cpp
        test_step_schedule.cpp
        test_step_schedule_section.cpp
        test_wsd_schedule.cpp
        test_wsd_schedule_section.cpp
        test_zero_non_finite.cpp
    DEPENDS
        failure_expectations
        tensor_values)
