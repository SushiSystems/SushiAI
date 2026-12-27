# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# train: the objectives, the step builders, the steps and the trainer.

sushiai_add_module(NAME train TIER layers
    SOURCES
        source/augmix_jsd_objective.cpp
        source/contrastive_logits.cpp
        source/contrastive_objective.cpp
        source/batch_feed.cpp
        source/channel_group.cpp
        source/channel_importance.cpp
        source/structured_pruner.cpp
        source/pruned_state.cpp
        source/quantization_calibrator.cpp
        source/quantization_plan.cpp
        source/cubic_sparsity.cpp
        source/distillation_objective.cpp
        source/averaged_teacher.cpp
        source/evaluation_teacher.cpp
        source/target_walk.cpp
        source/teacher_dataset.cpp
        source/pair_losses.cpp
        source/batch_role.cpp
        source/batch_step_factory.cpp
        source/binary_confusion.cpp
        source/binary_cross_entropy_objective.cpp
        source/buffer_update_recorder.cpp
        source/calibration.cpp
        source/class_loss_factories.cpp
        source/class_loss_objective.cpp
        source/class_targets.cpp
        source/class_terms.cpp
        source/class_vector.cpp
        source/single_label_targets.cpp
        source/carried_run_state.cpp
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
        source/freeze_phases.cpp
        source/adapter_rules.cpp
        source/freeze_rules.cpp
        source/lora_plus_assigner.cpp
        source/warmup_section.cpp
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
        source/loss_scale_feed.cpp
        source/loss_trace.cpp
        source/lr_finder.cpp
        source/margin_terms.cpp
        source/mean_squared_error_objective.cpp
        source/metric_goal.cpp
        source/metric_mean.cpp
        source/metric_sink_registry.cpp
        source/metrics.cpp
        source/micro_batch_step.cpp
        source/multi_label_objective.cpp
        source/mup_assigner.cpp
        source/objective.cpp
        source/objective_epoch.cpp
        source/ohem_objective.cpp
        source/hard_mining.cpp
        source/term_weights.cpp
        source/scheduled_term_weights.cpp
        source/scheduled_sum_factory.cpp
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
        source/sam_step.cpp
        source/spike_guard.cpp
        source/step_view.cpp
        source/steps.cpp
        source/sum_objective.cpp
        source/tensor_snapshot.cpp
        source/trainer.cpp
        source/trainer_sweep_step.cpp
        source/training_step.cpp
        source/update_cycle.cpp
        source/update_plan.cpp
        source/validation_runner.cpp
        source/value_histogram.cpp
        source/watched_metric.cpp
    PUBLIC_DEPENDS config data dtype failure graph nn optim seam shape
    PRIVATE_DEPENDS allocation autograd execution ops profile
    EXTERNAL_PUBLIC SushiRuntime::api SushiRuntime::core
    EXTERNAL_PRIVATE_LINKS SushiLog::text ${SA_PROFILER_LINKS})
