# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# training: the detection objectives and the steps that train them.

sushiai_add_module(NAME training TIER vision
    SOURCES
        source/anchor_bias_init.cpp
        source/anchor_objective.cpp
        source/anchor_objective_factory.cpp
        source/anchor_training_step.cpp
        source/best_shape_head_delta_rule.cpp
        source/detection_run_check.cpp
        source/detection_truth_check.cpp
        source/device_truth.cpp
        source/dice_objective.cpp
        source/dice_targets.cpp
        source/distribution_expectation_graph.cpp
        source/distribution_focal_loss.cpp
        source/focal_tversky_objective.cpp
        source/box_overlap_graph.cpp
        source/free_assigner_config.cpp
        source/free_assignment_stage.cpp
        source/free_batch_decoder.cpp
        source/free_bias_init.cpp
        source/free_branch_weights.cpp
        source/free_class_loss.cpp
        source/free_class_loss_choice.cpp
        source/free_detection_loss.cpp
        source/free_device_assignment.cpp
        source/free_device_stage.cpp
        source/free_loss_gains.cpp
        source/free_model_facts.cpp
        source/free_objective.cpp
        source/free_objective_factory.cpp
        source/free_host_assignment.cpp
        source/two_pass_detection_step.cpp
        source/head_delta_loss.cpp
        source/head_delta_rule_choice.cpp
        source/host_target_assignment.cpp
        source/loss_operands.cpp
        source/multi_scale_section.cpp
        source/pixel_cross_entropy_objective.cpp
        source/pixel_labels.cpp
        source/pixel_losses.cpp
        source/pixel_objective.cpp
        source/pixel_targets.cpp
        source/region_leaves.cpp
        source/segmentation_metrics.cpp
        source/shape_ratio_head_delta_rule.cpp
        source/truth_from_roles.cpp
        source/yolox_detection_loss.cpp
        source/yolox_host_assignment.cpp
        source/yolox_loss_settings.cpp
        source/yolox_model_facts.cpp
        source/yolox_objective.cpp
        source/yolox_objective_factory.cpp
    PUBLIC_DEPENDS config data dtype failure graph nn optim shape train vision/detect vision/segment
    PRIVATE_DEPENDS allocation device_kernels execution seam profile
    EXTERNAL_PUBLIC SushiRuntime::core
    EXTERNAL_PRIVATE_LINKS ${SA_PROFILER_LINKS})
