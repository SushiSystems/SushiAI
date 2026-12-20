/**************************************************************************/
/* SushiAI.hpp                                                            */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file SushiAI.hpp
 * @brief Includes the full public interface of the SushiAI library.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/version.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/config/registry.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/data_fit.hpp>
#include <SushiAI/config/json_writer.hpp>
#include <SushiAI/config/model_writer.hpp>

#include <SushiAI/log/sushiai_log_project.hpp>
#include <SushiAI/log/log.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/in_memory_fatal_sink.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/hash/fnv1a.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>

#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/precision.hpp>
#include <SushiAI/graph/cast_insertion.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/memory_plan.hpp>
#include <SushiAI/graph/arena.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/graph/fusion_selector.hpp>
#include <SushiAI/graph/node_range.hpp>
#include <SushiAI/graph/lowering.hpp>
#include <SushiAI/graph/lowering/rule.hpp>
#include <SushiAI/graph/lowering/unlowered.hpp>
#include <SushiAI/graph/lowering/context.hpp>
#include <SushiAI/graph/lowering/elementwise.hpp>
#include <SushiAI/graph/lowering/matmul.hpp>
#include <SushiAI/graph/lowering/row_index.hpp>
#include <SushiAI/graph/lowering/mask.hpp>
#include <SushiAI/graph/lowering/activation.hpp>
#include <SushiAI/graph/lowering/loss.hpp>
#include <SushiAI/graph/lowering/shape.hpp>
#include <SushiAI/graph/lowering/spatial.hpp>
#include <SushiAI/graph/lowering/norm.hpp>
#include <SushiAI/graph/lowering/fused.hpp>
#include <SushiAI/graph/lowering/random.hpp>
#include <SushiAI/graph/lowering/all.hpp>
#include <SushiAI/graph/replay_prelude.hpp>
#include <SushiAI/graph/dropout_mask.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/rematerialise.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/graph/state_id.hpp>
#include <SushiAI/graph/in_memory_precision_policy.hpp>
#include <SushiAI/graph/in_memory_step_recorder.hpp>

#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/autograd/tape.hpp>
#include <SushiAI/autograd/provenance.hpp>
#include <SushiAI/autograd/rule.hpp>
#include <SushiAI/autograd/rules/all.hpp>
#include <SushiAI/autograd/rules/elementwise.hpp>
#include <SushiAI/autograd/rules/linalg.hpp>
#include <SushiAI/autograd/rules/activation.hpp>
#include <SushiAI/autograd/rules/loss.hpp>
#include <SushiAI/autograd/rules/random.hpp>
#include <SushiAI/autograd/rules/shape.hpp>
#include <SushiAI/autograd/rules/spatial.hpp>
#include <SushiAI/autograd/rules/norm.hpp>
#include <SushiAI/autograd/gradcheck.hpp>

#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/unflatten.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/depthwise_conv2d.hpp>
#include <SushiAI/nn/max_pool2d.hpp>
#include <SushiAI/nn/avg_pool2d.hpp>
#include <SushiAI/nn/global_avg_pool.hpp>
#include <SushiAI/nn/dropout.hpp>
#include <SushiAI/nn/built_rows.hpp>
#include <SushiAI/nn/embedding.hpp>
#include <SushiAI/nn/layer_norm.hpp>
#include <SushiAI/nn/flatten.hpp>
#include <SushiAI/nn/leaky_relu.hpp>
#include <SushiAI/nn/upsample2d.hpp>
#include <SushiAI/nn/layer.hpp>
#include <SushiAI/nn/layer_stack.hpp>
#include <SushiAI/nn/layer_registry.hpp>
#include <SushiAI/nn/loss.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/buffer.hpp>
#include <SushiAI/nn/concat.hpp>
#include <SushiAI/nn/identity.hpp>
#include <SushiAI/nn/layer_node.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module_list.hpp>
#include <SushiAI/nn/module_node.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/nn/norm_fold.hpp>
#include <SushiAI/nn/node_attributes.hpp>
#include <SushiAI/nn/silu.hpp>
#include <SushiAI/nn/host_table.hpp>
#include <SushiAI/nn/trace.hpp>

#include <SushiAI/optim/step_scalars.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/gradient_transform_chain.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/adopt.hpp>
#include <SushiAI/optim/agreement_mask.hpp>
#include <SushiAI/optim/lion.hpp>
#include <SushiAI/optim/newton_schulz.hpp>
#include <SushiAI/optim/orthogonalizer.hpp>
#include <SushiAI/optim/muon_direction.hpp>
#include <SushiAI/optim/musgd.hpp>
#include <SushiAI/optim/muon.hpp>
#include <SushiAI/optim/name_pattern.hpp>
#include <SushiAI/optim/slot_router.hpp>
#include <SushiAI/optim/composite_optimizer.hpp>
#include <SushiAI/optim/unit_layout.hpp>
#include <SushiAI/optim/zero_non_finite.hpp>
#include <SushiAI/optim/clip_by_value.hpp>
#include <SushiAI/optim/clip_by_global_norm.hpp>
#include <SushiAI/optim/clip_by_block_rms.hpp>
#include <SushiAI/optim/adaptive_gradient_clip.hpp>
#include <SushiAI/optim/gradient_centralization.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>
#include <SushiAI/optim/optimizer_registry.hpp>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/data/materialised_dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>

#include <SushiAI/eager/segment.hpp>
#include <SushiAI/eager/scope_trace.hpp>
#include <SushiAI/eager/scope.hpp>
#include <SushiAI/eager/partition.hpp>
#include <SushiAI/eager/region_partitioner.hpp>
#include <SushiAI/eager/scope_partitioner.hpp>
#include <SushiAI/eager/region_signature.hpp>
#include <SushiAI/eager/storage_id.hpp>
#include <SushiAI/eager/region_boundary.hpp>

#if defined(SA_DISTRIBUTED)
#include <SushiAI/distribution/replica_plan.hpp>
#include <SushiAI/distribution/cluster_section.hpp>
#include <SushiAI/distribution/exact_sum.hpp>
#include <SushiAI/distribution/gradient_exchange.hpp>
#include <SushiAI/distribution/parameter_publish.hpp>
#include <SushiAI/distribution/replica_position.hpp>
#include <SushiAI/distribution/replica_serve_observer.hpp>
#include <SushiAI/distribution/replica_draws.hpp>
#include <SushiAI/distribution/replica_kernel.hpp>
#include <SushiAI/distribution/replica_model.hpp>
#include <SushiAI/distribution/replica_step.hpp>
#include <SushiAI/distribution/replica_task.hpp>
#include <SushiAI/distribution/exchange_targets.hpp>
#include <SushiAI/distribution/in_memory_replica_model.hpp>
#include <SushiAI/distribution/in_memory_replica_model_factory.hpp>
#include <SushiAI/distribution/in_memory_replica_serve_observer.hpp>
#endif
#include <SushiAI/eager/region_names.hpp>
#include <SushiAI/eager/slot_ledger.hpp>
#include <SushiAI/eager/region_table.hpp>
#include <SushiAI/eager/region_program.hpp>
#include <SushiAI/eager/storage_bank.hpp>
#include <SushiAI/eager/region_emitter.hpp>
#include <SushiAI/eager/step_executor.hpp>
#include <SushiAI/eager/region_executor.hpp>
#include <SushiAI/eager/session.hpp>
#include <SushiAI/eager/step.hpp>
#include <SushiAI/eager/in_memory_region_partitioner.hpp>
#include <SushiAI/eager/in_memory_step_executor.hpp>

#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/io/import_weights.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/io/checkpoint_average.hpp>
#include <SushiAI/io/imported_model.hpp>
#include <SushiAI/io/importer_registry.hpp>
#include <SushiAI/io/imported_model_writer.hpp>

#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/objective_registry.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/batch_step.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/train/micro_batch_step.hpp>
#include <SushiAI/train/update_cycle.hpp>
#include <SushiAI/train/ema_slots.hpp>
#include <SushiAI/train/feed.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/input_match.hpp>
#include <SushiAI/train/one_hot.hpp>
#include <SushiAI/train/parameter_groups.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/role_group_assigner.hpp>
#include <SushiAI/train/pattern_group_assigner.hpp>
#include <SushiAI/train/layer_decay_assigner.hpp>
#include <SushiAI/train/mup_assigner.hpp>
#include <SushiAI/train/parameter_group_registry.hpp>
#include <SushiAI/train/batch_role.hpp>
#include <SushiAI/train/binary_confusion.hpp>
#include <SushiAI/train/binary_cross_entropy_objective.hpp>
#include <SushiAI/train/decision_threshold.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/train/dense_targets.hpp>
#include <SushiAI/train/host_values.hpp>
#include <SushiAI/train/mean_squared_error_objective.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/multi_label_objective.hpp>
#include <SushiAI/train/step_view.hpp>
#include <SushiAI/train/role_match.hpp>
#include <SushiAI/train/metric_goal.hpp>
#include <SushiAI/train/metric_mean.hpp>
#include <SushiAI/train/metric_sink.hpp>
#include <SushiAI/train/jsonl_metric_sink.hpp>
#include <SushiAI/train/csv_metric_sink.hpp>
#include <SushiAI/train/metric_sink_registry.hpp>
#include <SushiAI/train/watched_metric.hpp>
#include <SushiAI/train/early_stopping.hpp>
#include <SushiAI/train/checkpoint_policy.hpp>
#include <SushiAI/train/spike_guard.hpp>
#include <SushiAI/train/run_monitor.hpp>
#include <SushiAI/train/validation_runner.hpp>
#include <SushiAI/train/lifecycle_sections.hpp>
#include <SushiAI/train/rate_sweep.hpp>
#include <SushiAI/train/loss_curve.hpp>
#include <SushiAI/train/tensor_snapshot.hpp>
#include <SushiAI/train/run_state_snapshot.hpp>
#include <SushiAI/train/sweep_step.hpp>
#include <SushiAI/train/trainer_sweep_step.hpp>
#include <SushiAI/train/lr_finder.hpp>

#include <SushiAI/nn/add.hpp>
#include <SushiAI/nn/channel_slice.hpp>
#include <SushiAI/nn/mish.hpp>
#include <SushiAI/optim/step_schedule.hpp>
#include <SushiAI/optim/step_schedule_section.hpp>
#include <SushiAI/optim/run_schedule.hpp>
#include <SushiAI/optim/apply_step_schedule.hpp>
#include <SushiAI/optim/cosine_schedule.hpp>
#include <SushiAI/optim/cosine_schedule_section.hpp>
#include <SushiAI/optim/gradient_accumulator.hpp>
#include <SushiAI/optim/gradient_clip.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/optim/update_gate.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/optim/weight_ema_section.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/rate_schedule_section.hpp>
#include <SushiAI/optim/rate_schedule_registry.hpp>
#include <SushiAI/optim/wsd_schedule.hpp>
#include <SushiAI/optim/wsd_schedule_section.hpp>
#include <SushiAI/optim/one_cycle_schedule.hpp>
#include <SushiAI/optim/one_cycle_schedule_section.hpp>
#include <SushiAI/optim/cosine_restarts_schedule.hpp>
#include <SushiAI/optim/cosine_restarts_schedule_section.hpp>
#include <SushiAI/optim/linear_schedule.hpp>
#include <SushiAI/optim/linear_schedule_section.hpp>
#include <SushiAI/optim/inverse_sqrt_schedule.hpp>
#include <SushiAI/optim/inverse_sqrt_schedule_section.hpp>
#include <SushiAI/optim/loss_scale_section.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/train/sum_objective.hpp>
#include <SushiAI/train/in_memory_objective.hpp>

#include <SushiAI/data/epoch.hpp>
#include <SushiAI/data/epoch_permutation.hpp>
#include <SushiAI/data/threaded_loader.hpp>
#include <SushiAI/data/in_memory_epoch_aware.hpp>

#include <SushiAI/config/json_events.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/io/memory_input.hpp>
#include <SushiAI/io/zip_archive.hpp>
#include <SushiAI/io/pickle_reader.hpp>
#include <SushiAI/io/pickle_data.hpp>
#include <SushiAI/io/torch_archive.hpp>
#include <SushiAI/io/filter_layout.hpp>
#include <SushiAI/optim/run_state.hpp>

#include <SushiAI/failure/failure_block_counter.hpp>
#include <SushiAI/failure/in_memory_failure_block_counter.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/execution/runtime_access.hpp>
#include <SushiAI/execution/runtime_backend.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiAI/execution/step_tasks.hpp>
#include <SushiAI/graph/host_evaluator.hpp>
#include <SushiAI/graph/in_memory_descent_recorder.hpp>
#include <SushiAI/graph/run_counter.hpp>
#include <SushiAI/graph/tensor_source.hpp>
#include <SushiAI/graph/precision_section.hpp>
#include <SushiAI/graph/fusion_section.hpp>
#include <SushiAI/graph/rematerialise_section.hpp>
#include <SushiAI/data/batch_allocator.hpp>
#include <SushiAI/data/in_memory_dataset.hpp>
#include <SushiAI/eager/trailing_ledger.hpp>
#include <SushiAI/io/in_memory_importer.hpp>
#include <SushiAI/autograd/rules/broadcast.hpp>
#include <SushiAI/config/data_adapt.hpp>
#include <SushiAI/config/data_normalise.hpp>
#include <SushiAI/config/input_normalise.hpp>
#include <SushiAI/eager/trailing_chain.hpp>
#include <SushiAI/eager/trailing_spec.hpp>
#include <SushiAI/graph/buffer_update_recorder.hpp>
#include <SushiAI/graph/lowering/broadcast.hpp>
#include <SushiAI/graph/permuted_copy.hpp>
#include <SushiAI/interchange/axis_translation.hpp>
#include <SushiAI/interchange/caffe_net.hpp>
#include <SushiAI/interchange/constant_folding.hpp>
#include <SushiAI/interchange/onnx_graph.hpp>
#include <SushiAI/interchange/tensor_bytes.hpp>
#include <SushiAI/interchange/caffe_writer.hpp>
#include <SushiAI/interchange/onnx_writer.hpp>
#include <SushiAI/io/inflate.hpp>
#include <SushiAI/io/name_map.hpp>
#include <SushiAI/io/npy_reader.hpp>
#include <SushiAI/io/npz_weight_source.hpp>
#include <SushiAI/io/protobuf_text.hpp>
#include <SushiAI/io/protobuf_wire.hpp>
#include <SushiAI/io/safetensors_reader.hpp>
#include <SushiAI/io/safetensors_weight_source.hpp>
#include <SushiAI/io/torch_weight_source.hpp>
#include <SushiAI/io/weight_import.hpp>
#include <SushiAI/io/weight_source.hpp>
#include <SushiAI/io/exported_model.hpp>
#include <SushiAI/io/exported_model_writer.hpp>
#include <SushiAI/io/exporter_registry.hpp>
#include <SushiAI/io/model_files.hpp>
#include <SushiAI/io/pickle_writer.hpp>
#include <SushiAI/io/protobuf_text_writer.hpp>
#include <SushiAI/io/protobuf_wire_writer.hpp>
#include <SushiAI/io/safetensors_writer.hpp>
#include <SushiAI/io/torch_writer.hpp>
#include <SushiAI/io/weight_export.hpp>
#include <SushiAI/io/zip_writer.hpp>
#include <SushiAI/nn/elementwise_binary.hpp>
#include <SushiAI/nn/input_leaves.hpp>
#include <SushiAI/nn/softmax.hpp>
#include <SushiAI/nn/transpose.hpp>
#include <SushiAI/train/extra_input_copy.hpp>
#include <SushiAI/train/extra_inputs.hpp>
#include <SushiAI/train/kept_rows.hpp>
#include <SushiAI/train/leaf_writes.hpp>
#include <SushiAI/train/loss_trace.hpp>
#include <SushiAI/train/objective_output.hpp>
#include <SushiAI/train/row_mask.hpp>

/** @brief Short alias for the library's namespace, matching sb:: and sr::. */
namespace sa = SushiAI;
