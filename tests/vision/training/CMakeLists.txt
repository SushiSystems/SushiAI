# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module vision/training; see cmake/SushiAITestProgram.cmake.

# The profiler suite of test_two_pass_detection_step.cpp reads a record; its helpers come with the profiler.
set(SUSHIAI_VISION_TRAINING_PROFILED_DEPENDS)
if(SA_ENABLE_PROFILER)
    list(APPEND SUSHIAI_VISION_TRAINING_PROFILED_DEPENDS profile_records)
endif()

sushiai_add_test_program(OWNER vision/training
    SOURCES
        compile_anchor_head.cpp
        compile_detection_step.cpp
        compile_free_loss_terms.cpp
        compile_host_assignment.cpp
        compile_yolox_loss_terms.cpp
        test_anchor_bias_init.cpp
        test_anchor_objective.cpp
        test_anchor_objective_factory.cpp
        test_anchor_training_step.cpp
        test_best_shape_head_delta_rule.cpp
        test_box_overlap_graph.cpp
        test_detection_run_check.cpp
        test_detection_truth_check.cpp
        test_dice_objective.cpp
        test_dice_targets.cpp
        test_distribution_expectation_graph.cpp
        test_distribution_focal_loss.cpp
        test_focal_tversky_objective.cpp
        test_free_assignment_stage.cpp
        test_free_batch_decoder.cpp
        test_free_bias_init.cpp
        test_free_branch_weights.cpp
        test_free_class_loss.cpp
        test_free_class_loss_choice.cpp
        test_free_detection_loss.cpp
        test_free_device_assignment.cpp
        test_free_host_assignment.cpp
        ../../support/free_detection_loss_host.cpp
        ../../support/test_free_detection_loss_host.cpp
        test_free_loss_gains.cpp
        test_free_model_facts.cpp
        test_free_objective.cpp
        test_free_objective_factory.cpp
        test_head_delta_loss.cpp
        test_head_delta_rule.cpp
        test_head_delta_rule_choice.cpp
        test_multi_scale_section.cpp
        test_pixel_cross_entropy_objective.cpp
        test_pixel_extents.cpp
        test_pixel_labels.cpp
        test_pixel_losses.cpp
        test_pixel_targets.cpp
        test_segmentation_metrics.cpp
        test_shape_ratio_head_delta_rule.cpp
        test_step_losses.cpp
        test_truth_from_roles.cpp
        test_two_pass_detection_step.cpp
        test_yolox_detection_loss.cpp
        test_yolox_host_assignment.cpp
        test_yolox_loss_settings.cpp
        test_yolox_model_facts.cpp
        test_yolox_objective.cpp
        test_yolox_objective_factory.cpp
    DEPENDS
        engine_fixture
        failure_expectations
        reference_files
        seeded_noise
        tensor_values
        vision/blocks
        ${SUSHIAI_VISION_TRAINING_PROFILED_DEPENDS}
    LINKS
        ${SA_PROFILER_LINKS}
    INCLUDES
        "${SA_PROFILE_GENERATED_INCLUDE}")
