# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# The test program of the module train; see cmake/SushiAITestProgram.cmake.

# The zone test reads a profiling record, so it is built only with the profiler.
set(SUSHIAI_TRAIN_TEST_PROFILED)
set(SUSHIAI_TRAIN_TEST_PROFILED_DEPENDS)
if(SA_ENABLE_PROFILER)
    list(APPEND SUSHIAI_TRAIN_TEST_PROFILED test_trainer/test_zones.cpp)
    list(APPEND SUSHIAI_TRAIN_TEST_PROFILED_DEPENDS profile_records)
endif()

sushiai_add_test_program(OWNER train
    SOURCES
        compile_sweep_step.cpp
        compile_training_graph.cpp
        test_batch_role.cpp
        test_batch_step.cpp
        test_binary_confusion.cpp
        test_binary_cross_entropy_objective.cpp
        test_buffer_update_recorder.cpp
        test_checkpoint_policy.cpp
        test_csv_metric_sink.cpp
        test_decision_threshold.cpp
        test_dense_losses.cpp
        test_dense_targets.cpp
        test_early_stopping.cpp
        test_ema_slots.cpp
        test_evaluation_step.cpp
        test_extra_input_copy.cpp
        test_extra_inputs.cpp
        test_feed.cpp
        test_host_values.cpp
        test_in_memory_objective.cpp
        test_input_match.cpp
        test_jsonl_metric_sink.cpp
        test_kept_rows.cpp
        test_layer_decay_assigner.cpp
        test_leaf_writes.cpp
        test_lifecycle_sections.cpp
        test_loss_curve.cpp
        test_loss_trace.cpp
        test_lr_finder.cpp
        test_mean_squared_error_objective.cpp
        test_metric_goal.cpp
        test_metric_mean.cpp
        test_metric_sink.cpp
        test_metric_sink_registry.cpp
        test_metrics.cpp
        test_micro_batch_step.cpp
        test_multi_label_objective.cpp
        test_mup_assigner.cpp
        test_objective.cpp
        test_objective_context.cpp
        test_objective_output.cpp
        test_objective_registry.cpp
        test_one_hot.cpp
        test_parameter_group_assigner.cpp
        test_parameter_group_registry.cpp
        test_parameter_groups.cpp
        test_pattern_group_assigner.cpp
        test_rate_sweep.cpp
        test_role_group_assigner.cpp
        test_role_match.cpp
        test_row_mask.cpp
        test_run_monitor.cpp
        test_run_state_snapshot.cpp
        test_spike_guard.cpp
        test_step_view.cpp
        test_steps.cpp
        test_sum_objective.cpp
        test_tensor_snapshot.cpp
        test_trainer/test_accumulation.cpp
        test_trainer/test_after_update.cpp
        test_trainer/test_compile_once.cpp
        test_trainer/test_convergence.cpp
        test_trainer/test_dense_objectives.cpp
        test_trainer/test_determinism.cpp
        test_trainer/test_dropout.cpp
        test_trainer/test_fused_optimizer.cpp
        test_trainer/test_fusion_numerics.cpp
        test_trainer/test_learning_curve.cpp
        test_trainer/test_loss_scaling.cpp
        test_trainer/test_metric_values.cpp
        test_trainer/test_mixed_precision.cpp
        test_trainer/test_resilience.cpp
        test_trainer/test_static_memory.cpp
        test_trainer/test_unwritten_leaf.cpp
        test_trainer_sweep_step.cpp
        test_training_step.cpp
        test_update_cycle.cpp
        test_validation_runner.cpp
        test_watched_metric.cpp
        ${SUSHIAI_TRAIN_TEST_PROFILED}
    DEPENDS
        classifier_objective
        failure_expectations
        sample_models
        seeded_noise
        tensor_values
        ${SUSHIAI_TRAIN_TEST_PROFILED_DEPENDS}
    LINKS
        ${SA_PROFILER_LINKS}
    INCLUDES
        "${SA_PROFILE_GENERATED_INCLUDE}")
