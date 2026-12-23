# tests/layers/train

The tests of the module `layers/train`, one file per header of `modules/layers/train/include/`. The suite prefix of a case gives its ctest label.

## Test files

Each test file has a page beside it that says what its cases pin. `named_bindings.hpp` holds the
helpers the parameter group tests share: `named_binding`, `span_of` and `groups_section`.
`class_loss_probe.hpp` compiles the loss of an objective over float64 logits and builds its
batches, for value and gradient checks.
`sweep_fakes.hpp` holds what the tests of the range test share: `make_pair_slot`, the keeper
`ScalarKeeper` and the step `ScriptedStep`.

| Test file | Page |
| --- | --- |
| `test_class_loss_objective.cpp` | [`test_class_loss_objective.md`](test_class_loss_objective.md) |
| `test_class_loss_factories.cpp` | [`test_class_loss_factories.md`](test_class_loss_factories.md) |
| `test_class_targets.cpp` | [`test_class_targets.md`](test_class_targets.md) |
| `test_single_label_targets.cpp` | [`test_single_label_targets.md`](test_single_label_targets.md) |
| `test_class_terms.cpp` | [`test_class_terms.md`](test_class_terms.md) |
| `test_class_vector.cpp` | [`test_class_vector.md`](test_class_vector.md) |
| `test_margin_terms.cpp` | [`test_margin_terms.md`](test_margin_terms.md) |
| `test_hard_mining.cpp` | [`test_hard_mining.md`](test_hard_mining.md) |
| `test_ohem_objective.cpp` | [`test_ohem_objective.md`](test_ohem_objective.md) |
| `test_row_loss_source.cpp` | [`test_row_loss_source.md`](test_row_loss_source.md) |
| `test_adapter_rules.cpp` | [`test_adapter_rules.md`](test_adapter_rules.md) |
| `test_lora_plus_assigner.cpp` | [`test_lora_plus_assigner.md`](test_lora_plus_assigner.md) |
| `test_contrastive_logits.cpp` | [`test_contrastive_logits.md`](test_contrastive_logits.md) |
| `test_contrastive_objective.cpp` | [`test_contrastive_objective.md`](test_contrastive_objective.md) |
| `test_distillation_objective.cpp` | [`test_distillation_objective.md`](test_distillation_objective.md) |
| `test_batch_feed.cpp` | [`test_batch_feed.md`](test_batch_feed.md) |
| `test_channel_importance.cpp` | [`test_channel_importance.md`](test_channel_importance.md) |
| `test_cubic_sparsity.cpp` | [`test_cubic_sparsity.md`](test_cubic_sparsity.md) |
| `test_quantization_calibrator.cpp` | [`test_quantization_calibrator.md`](test_quantization_calibrator.md) |
| `test_quantization_plan.cpp` | [`test_quantization_plan.md`](test_quantization_plan.md) |
| `test_value_histogram.cpp` | [`test_value_histogram.md`](test_value_histogram.md) |
| `test_structured_pruner.cpp` | [`test_structured_pruner.md`](test_structured_pruner.md) |
| `test_channel_group.cpp` | [`test_channel_group.md`](test_channel_group.md) |
| `test_pruned_state.cpp` | [`test_pruned_state.md`](test_pruned_state.md) |
| `test_averaged_teacher.cpp` | [`test_averaged_teacher.md`](test_averaged_teacher.md) |
| `test_evaluation_teacher.cpp` | [`test_evaluation_teacher.md`](test_evaluation_teacher.md) |
| `test_teacher_dataset.cpp` | [`test_teacher_dataset.md`](test_teacher_dataset.md) |
| `test_pair_losses.cpp` | [`test_pair_losses.md`](test_pair_losses.md) |
| `test_term_weights.cpp` | [`test_term_weights.md`](test_term_weights.md) |
| `test_scheduled_term_weights.cpp` | [`test_scheduled_term_weights.md`](test_scheduled_term_weights.md) |
| `test_scheduled_sum_factory.cpp` | [`test_scheduled_sum_factory.md`](test_scheduled_sum_factory.md) |
| `test_objective_epoch.cpp` | [`test_objective_epoch.md`](test_objective_epoch.md) |
| `test_binary_confusion.cpp` | [`test_binary_confusion.md`](test_binary_confusion.md) |
| `test_calibration.cpp` | [`test_calibration.md`](test_calibration.md) |
| `test_dense_losses.cpp` | [`test_dense_losses.md`](test_dense_losses.md) |
| `test_dense_targets.cpp` | [`test_dense_targets.md`](test_dense_targets.md) |
| `test_in_memory_objective.cpp` | [`test_in_memory_objective.md`](test_in_memory_objective.md) |
| `test_input_match.cpp` | [`test_input_match.md`](test_input_match.md) |
| `test_leaf_writes.cpp` | [`test_leaf_writes.md`](test_leaf_writes.md) |
| `test_ema_slots.cpp` | [`test_ema_slots.md`](test_ema_slots.md) |
| `test_freeze_rules.cpp` | [`test_freeze_rules.md`](test_freeze_rules.md) |
| `test_freeze_phases.cpp` | [`test_freeze_phases.md`](test_freeze_phases.md) |
| `test_warmup_section.cpp` | [`test_warmup_section.md`](test_warmup_section.md) |
| `test_carried_run_state.cpp` | [`test_carried_run_state.md`](test_carried_run_state.md) |
| `test_metrics.cpp` | [`test_metrics.md`](test_metrics.md) |
| `test_objective.cpp` | [`test_objective.md`](test_objective.md) |
| `test_objective_context.cpp` | [`test_objective_context.md`](test_objective_context.md) |
| `test_objective_output.cpp` | [`test_objective_output.md`](test_objective_output.md) |
| `test_row_mask.cpp` | [`test_row_mask.md`](test_row_mask.md) |
| `test_objective_registry.cpp` | [`test_objective_registry.md`](test_objective_registry.md) |
| `test_one_hot.cpp` | [`test_one_hot.md`](test_one_hot.md) |
| `test_role_match.cpp` | [`test_role_match.md`](test_role_match.md) |
| `test_steps.cpp` | [`test_steps.md`](test_steps.md) |
| `test_sum_objective.cpp` | [`test_sum_objective.md`](test_sum_objective.md) |
| `test_evaluation_step.cpp` | [`test_evaluation_step.md`](test_evaluation_step.md) |
| `test_extra_inputs.cpp` | [`test_extra_inputs.md`](test_extra_inputs.md) |
| `test_buffer_update_recorder.cpp` | [`test_buffer_update_recorder.md`](test_buffer_update_recorder.md) |
| `test_micro_batch_step.cpp` | [`test_micro_batch_step.md`](test_micro_batch_step.md) |
| `test_batch_step_factory.cpp` | [`test_batch_step_factory.md`](test_batch_step_factory.md) |
| `test_trainer/test_accumulation.cpp` | [`test_trainer/test_accumulation.md`](test_trainer/test_accumulation.md) |
| `test_trainer/test_convergence.cpp` | [`test_trainer/test_convergence.md`](test_trainer/test_convergence.md) |
| `test_trainer/test_dense_objectives.cpp` | [`test_trainer/test_dense_objectives.md`](test_trainer/test_dense_objectives.md) |
| `test_trainer/test_dropout.cpp` | [`test_trainer/test_dropout.md`](test_trainer/test_dropout.md) |
| `test_trainer/test_resilience.cpp` | [`test_trainer/test_resilience.md`](test_trainer/test_resilience.md) |
| `test_trainer/test_mixed_precision.cpp` | [`test_trainer/test_mixed_precision.md`](test_trainer/test_mixed_precision.md) |
| `test_trainer/test_compile_once.cpp` | [`test_trainer/test_compile_once.md`](test_trainer/test_compile_once.md) |
| `test_trainer/test_zones.cpp` | [`test_trainer/test_zones.md`](test_trainer/test_zones.md) |
| `test_trainer/test_determinism.cpp` | [`test_trainer/test_determinism.md`](test_trainer/test_determinism.md) |
| `test_trainer/test_fused_optimizer.cpp` | [`test_trainer/test_fused_optimizer.md`](test_trainer/test_fused_optimizer.md) |
| `test_trainer/test_fusion_numerics.cpp` | [`test_trainer/test_fusion_numerics.md`](test_trainer/test_fusion_numerics.md) |
| `test_trainer/test_loss_scaling.cpp` | [`test_trainer/test_loss_scaling.md`](test_trainer/test_loss_scaling.md) |
| `test_trainer/test_learning_curve.cpp` | [`test_trainer/test_learning_curve.md`](test_trainer/test_learning_curve.md) |
| `test_trainer/test_static_memory.cpp` | [`test_trainer/test_static_memory.md`](test_trainer/test_static_memory.md) |
| `test_trainer/test_unwritten_leaf.cpp` | [`test_trainer/test_unwritten_leaf.md`](test_trainer/test_unwritten_leaf.md) |
| `test_trainer/test_metric_values.cpp` | [`test_trainer/test_metric_values.md`](test_trainer/test_metric_values.md) |
| `test_kept_rows.cpp` | [`test_kept_rows.md`](test_kept_rows.md) |
| `test_extra_input_copy.cpp` | [`test_extra_input_copy.md`](test_extra_input_copy.md) |
| `test_parameter_group_assigner.cpp` | [`test_parameter_group_assigner.md`](test_parameter_group_assigner.md) |
| `test_role_group_assigner.cpp` | [`test_role_group_assigner.md`](test_role_group_assigner.md) |
| `test_pattern_group_assigner.cpp` | [`test_pattern_group_assigner.md`](test_pattern_group_assigner.md) |
| `test_layer_decay_assigner.cpp` | [`test_layer_decay_assigner.md`](test_layer_decay_assigner.md) |
| `test_mup_assigner.cpp` | [`test_mup_assigner.md`](test_mup_assigner.md) |
| `test_parameter_group_registry.cpp` | [`test_parameter_group_registry.md`](test_parameter_group_registry.md) |
| `test_binary_cross_entropy_objective.cpp, test_multi_label_objective.cpp, test_mean_squared_error_objective.cpp, test_objective.cpp` | [`test_binary_cross_entropy_objective.md`](test_binary_cross_entropy_objective.md) |
| `test_checkpoint_policy.cpp` | [`test_checkpoint_policy.md`](test_checkpoint_policy.md) |
| `test_csv_metric_sink.cpp` | [`test_csv_metric_sink.md`](test_csv_metric_sink.md) |
| `test_early_stopping.cpp` | [`test_early_stopping.md`](test_early_stopping.md) |
| `test_jsonl_metric_sink.cpp` | [`test_jsonl_metric_sink.md`](test_jsonl_metric_sink.md) |
| `test_lifecycle_sections.cpp` | [`test_lifecycle_sections.md`](test_lifecycle_sections.md) |
| `test_metric_goal.cpp` | [`test_metric_goal.md`](test_metric_goal.md) |
| `test_metric_mean.cpp` | [`test_metric_mean.md`](test_metric_mean.md) |
| `test_metric_sink.cpp` | [`test_metric_sink.md`](test_metric_sink.md) |
| `test_metric_sink_registry.cpp` | [`test_metric_sink_registry.md`](test_metric_sink_registry.md) |
| `test_run_monitor.cpp` | [`test_run_monitor.md`](test_run_monitor.md) |
| `test_spike_guard.cpp` | [`test_spike_guard.md`](test_spike_guard.md) |
| `test_validation_runner.cpp` | [`test_validation_runner.md`](test_validation_runner.md) |
| `test_watched_metric.cpp` | [`test_watched_metric.md`](test_watched_metric.md) |
| `test_rate_sweep.cpp` | [`test_rate_sweep.md`](test_rate_sweep.md) |
| `test_loss_curve.cpp` | [`test_loss_curve.md`](test_loss_curve.md) |
| `test_tensor_snapshot.cpp` | [`test_tensor_snapshot.md`](test_tensor_snapshot.md) |
| `test_run_state_snapshot.cpp` | [`test_run_state_snapshot.md`](test_run_state_snapshot.md) |
| `compile_sweep_step.cpp` | [`compile_sweep_step.md`](compile_sweep_step.md) |
| `compile_batch_fed.cpp` | [`compile_batch_fed.md`](compile_batch_fed.md) |
| `compile_staged_batch_step.cpp` | [`compile_staged_batch_step.md`](compile_staged_batch_step.md) |
| `test_trainer_sweep_step.cpp` | [`test_trainer_sweep_step.md`](test_trainer_sweep_step.md) |
| `test_lr_finder.cpp` | [`test_lr_finder.md`](test_lr_finder.md) |
