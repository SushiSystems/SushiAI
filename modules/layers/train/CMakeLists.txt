# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# train: the objectives, the step builders, the steps and the trainer.

sushiai_add_module(NAME train TIER layers
    SOURCES
        source/batch_role.cpp
        source/binary_confusion.cpp
        source/binary_cross_entropy_objective.cpp
        source/buffer_update_recorder.cpp
        source/checkpoint_policy.cpp
        source/csv_metric_sink.cpp
        source/decision_threshold.cpp
        source/dense_losses.cpp
        source/dense_objective.cpp
        source/dense_targets.cpp
        source/early_stopping.cpp
        source/ema_slots.cpp
        source/evaluation_step.cpp
        source/extra_input_copy.cpp
        source/extra_inputs.cpp
        source/feed.cpp
        source/group_section.cpp
        source/host_values.cpp
        source/in_memory_objective.cpp
        source/input_match.cpp
        source/jsonl_metric_sink.cpp
        source/kept_scalars.cpp
        source/layer_decay_assigner.cpp
        source/leaf_writes.cpp
        source/lifecycle_sections.cpp
        source/loss_curve.cpp
        source/loss_trace.cpp
        source/lr_finder.cpp
        source/mean_squared_error_objective.cpp
        source/metric_goal.cpp
        source/metric_mean.cpp
        source/metric_sink_registry.cpp
        source/metrics.cpp
        source/micro_batch_step.cpp
        source/multi_label_objective.cpp
        source/mup_assigner.cpp
        source/objective.cpp
        source/objective_context.cpp
        source/objective_output.cpp
        source/objective_registry.cpp
        source/one_hot.cpp
        source/parameter_group_assigner.cpp
        source/parameter_group_registry.cpp
        source/pattern_group_assigner.cpp
        source/rate_sweep.cpp
        source/role_group_assigner.cpp
        source/role_match.cpp
        source/row_mask.cpp
        source/run_monitor.cpp
        source/run_state_snapshot.cpp
        source/spike_guard.cpp
        source/step_view.cpp
        source/steps.cpp
        source/sum_objective.cpp
        source/tensor_snapshot.cpp
        source/trainer.cpp
        source/trainer_sweep_step.cpp
        source/training_step.cpp
        source/update_cycle.cpp
        source/validation_runner.cpp
        source/watched_metric.cpp
    PUBLIC_DEPENDS config data dtype failure graph nn optim seam shape
    PRIVATE_DEPENDS allocation autograd execution profile
    EXTERNAL_PUBLIC SushiRuntime::api SushiRuntime::core
    EXTERNAL_PRIVATE_LINKS SushiLog::text ${SA_PROFILER_LINKS})
