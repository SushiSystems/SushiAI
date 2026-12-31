/**************************************************************************/
/* vision.hpp                                                             */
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
 * @file vision.hpp
 * @brief Includes every public header of the vision domain, and not SushiAI.hpp.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/vision/imaging/affine.hpp>
#include <SushiAI/vision/imaging/affine_transform.hpp>
#include <SushiAI/vision/imaging/aspect_pad_transform.hpp>
#include <SushiAI/vision/imaging/augmix_transform.hpp>
#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/clahe_transform.hpp>
#include <SushiAI/vision/imaging/coarse_dropout_transform.hpp>
#include <SushiAI/vision/imaging/color_jitter_transform.hpp>
#include <SushiAI/vision/imaging/dataset_partners.hpp>
#include <SushiAI/vision/imaging/elastic_transform.hpp>
#include <SushiAI/vision/imaging/flip.hpp>
#include <SushiAI/vision/imaging/flip_transform.hpp>
#include <SushiAI/vision/imaging/full_affine_transform.hpp>
#include <SushiAI/vision/imaging/gaussian_blur_transform.hpp>
#include <SushiAI/vision/imaging/gray.hpp>
#include <SushiAI/vision/imaging/grayscale_transform.hpp>
#include <SushiAI/vision/imaging/grid_mask_transform.hpp>
#include <SushiAI/vision/imaging/hsv.hpp>
#include <SushiAI/vision/imaging/hsv_transform.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>
#include <SushiAI/vision/imaging/labels.hpp>
#include <SushiAI/vision/imaging/darknet_augment.hpp>
#include <SushiAI/vision/imaging/darknet_letterbox.hpp>
#include <SushiAI/vision/imaging/darknet_resize.hpp>
#include <SushiAI/vision/imaging/fit_transform.hpp>
#include <SushiAI/vision/imaging/letterbox.hpp>
#include <SushiAI/vision/imaging/magnitude_policy_transform.hpp>
#include <SushiAI/vision/imaging/mask_source.hpp>
#include <SushiAI/vision/imaging/min_iou_crop_transform.hpp>
#include <SushiAI/vision/imaging/mosaic.hpp>
#include <SushiAI/vision/imaging/mosaic_transform.hpp>
#include <SushiAI/vision/imaging/mosaic9_transform.hpp>
#include <SushiAI/vision/imaging/motion_blur_transform.hpp>
#include <SushiAI/vision/imaging/object_centric_crop_transform.hpp>
#include <SushiAI/vision/imaging/one_of_pixel_transform.hpp>
#include <SushiAI/vision/imaging/partner_mixup_transform.hpp>
#include <SushiAI/vision/imaging/partner_source.hpp>
#include <SushiAI/vision/imaging/partner_transform.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>
#include <SushiAI/vision/imaging/polygon.hpp>
#include <SushiAI/vision/imaging/random.hpp>
#include <SushiAI/vision/imaging/random_erasing_transform.hpp>
#include <SushiAI/vision/imaging/random_resized_crop_transform.hpp>
#include <SushiAI/vision/imaging/raw_cache.hpp>
#include <SushiAI/vision/imaging/rectangle.hpp>
#include <SushiAI/vision/imaging/reference_order.hpp>
#include <SushiAI/vision/imaging/resize.hpp>
#include <SushiAI/vision/imaging/rot90_transform.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>
#include <SushiAI/vision/imaging/sample_loading.hpp>
#include <SushiAI/vision/imaging/sample_source.hpp>
#include <SushiAI/vision/imaging/sensor_noise_transform.hpp>
#include <SushiAI/vision/imaging/sharpness_transform.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>
#include <SushiAI/vision/imaging/tone_transform.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>
#include <SushiAI/vision/imaging/vertical_flip_transform.hpp>

#include <SushiAI/vision/detect/free/anchor_leaves.hpp>
#include <SushiAI/vision/detect/free/anchors.hpp>
#include <SushiAI/vision/detect/free/assigner.hpp>
#include <SushiAI/vision/detect/free/assigner_config.hpp>
#include <SushiAI/vision/detect/assignment.hpp>
#include <SushiAI/vision/detect/average_precision.hpp>
#include <SushiAI/vision/detect/free/box_coding.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/box_merger.hpp>
#include <SushiAI/vision/detect/box_merger_choice.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>
#include <SushiAI/vision/detect/detections_topk.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/detect/iou.hpp>
#include <SushiAI/vision/detect/labelled_boxes.hpp>
#include <SushiAI/vision/detect/level_rows.hpp>
#include <SushiAI/vision/detect/prediction_shape.hpp>
#include <SushiAI/vision/detect/free/target_leaves.hpp>
#include <SushiAI/vision/detect/free/distribution_expectation.hpp>
#include <SushiAI/vision/detect/free/distribution_targets.hpp>
#include <SushiAI/vision/detect/free/free_task.hpp>
#include <SushiAI/vision/detect/free/head_contract.hpp>
#include <SushiAI/vision/detect/top_k.hpp>
#include <SushiAI/vision/detect/weighted_box_fusion.hpp>

#include <SushiAI/vision/blocks/attention.hpp>
#include <SushiAI/vision/blocks/bottleneck.hpp>
#include <SushiAI/vision/blocks/c2psa.hpp>
#include <SushiAI/vision/blocks/c3k.hpp>
#include <SushiAI/vision/blocks/c3k2.hpp>
#include <SushiAI/vision/blocks/conv_norm.hpp>
#include <SushiAI/vision/blocks/detect_head.hpp>
#include <SushiAI/vision/blocks/psa_block.hpp>
#include <SushiAI/vision/blocks/sppf.hpp>
#include <SushiAI/vision/blocks/convnext_block.hpp>
#include <SushiAI/vision/blocks/global_response_norm.hpp>
#include <SushiAI/vision/blocks/patch_embed.hpp>
#include <SushiAI/vision/blocks/rotary_embedding_2d.hpp>
#include <SushiAI/vision/blocks/squeeze_excite.hpp>
#include <SushiAI/vision/blocks/token_attention.hpp>
#include <SushiAI/vision/blocks/token_feed_forward.hpp>
#include <SushiAI/vision/blocks/token_norm.hpp>
#include <SushiAI/vision/blocks/token_pool.hpp>
#include <SushiAI/vision/blocks/vit_block.hpp>

#include <SushiAI/vision/datasets/batch_inputs.hpp>
#include <SushiAI/vision/datasets/binary_collator.hpp>
#include <SushiAI/vision/datasets/chain_recipe.hpp>
#include <SushiAI/vision/datasets/cifar.hpp>
#include <SushiAI/vision/datasets/classification_collator.hpp>
#include <SushiAI/vision/datasets/coco_json.hpp>
#include <SushiAI/vision/datasets/collator.hpp>
#include <SushiAI/vision/datasets/compose_recipe.hpp>
#include <SushiAI/vision/datasets/copy_paste_transform.hpp>
#include <SushiAI/vision/datasets/csv.hpp>
#include <SushiAI/vision/datasets/detection_collator.hpp>
#include <SushiAI/vision/datasets/fit_mask.hpp>
#include <SushiAI/vision/datasets/fit_sample.hpp>
#include <SushiAI/vision/datasets/fitted_sample.hpp>
#include <SushiAI/vision/datasets/idx.hpp>
#include <SushiAI/vision/datasets/idx_file.hpp>
#include <SushiAI/vision/datasets/image_extensions.hpp>
#include <SushiAI/vision/datasets/image_file.hpp>
#include <SushiAI/vision/datasets/image_folder.hpp>
#include <SushiAI/vision/datasets/load_sample_image.hpp>
#include <SushiAI/vision/datasets/load_sample_mask.hpp>
#include <SushiAI/vision/datasets/mask_png.hpp>
#include <SushiAI/vision/datasets/mnist.hpp>
#include <SushiAI/vision/datasets/multi_label_collator.hpp>
#include <SushiAI/vision/datasets/preset_recipe.hpp>
#include <SushiAI/vision/datasets/reader_dataset.hpp>
#include <SushiAI/vision/datasets/reader_section.hpp>
#include <SushiAI/vision/datasets/reader_table.hpp>
#include <SushiAI/vision/datasets/regression_collator.hpp>
#include <SushiAI/vision/datasets/sample.hpp>
#include <SushiAI/vision/datasets/segmentation_collator.hpp>
#include <SushiAI/vision/datasets/split_audit.hpp>
#include <SushiAI/vision/datasets/stored_pixels.hpp>
#include <SushiAI/vision/datasets/table_dataset.hpp>
#include <SushiAI/vision/datasets/task_table.hpp>
#include <SushiAI/vision/datasets/transform_table.hpp>
#include <SushiAI/vision/datasets/value_table.hpp>
#include <SushiAI/vision/datasets/voc_xml.hpp>
#include <SushiAI/vision/datasets/weighted_collator.hpp>
#include <SushiAI/vision/datasets/xml_element.hpp>
#include <SushiAI/vision/datasets/yolo_txt.hpp>

#include <SushiAI/vision/codecs/decode_image.hpp>
#include <SushiAI/vision/codecs/decode_options.hpp>
#include <SushiAI/vision/codecs/image_format.hpp>
#include <SushiAI/vision/codecs/jpeg_compression_transform.hpp>
#include <SushiAI/vision/codecs/jpeg_decoder.hpp>
#include <SushiAI/vision/codecs/png_decoder.hpp>

#include <SushiAI/vision/registration/registration.hpp>

#include <SushiAI/vision/detect/anchor/anchor_clustering.hpp>
#include <SushiAI/vision/detect/anchor/anchor_count.hpp>
#include <SushiAI/vision/detect/anchor/anchor_fit.hpp>
#include <SushiAI/vision/detect/anchor/anchor_layout.hpp>
#include <SushiAI/vision/detect/anchor/anchor_review.hpp>
#include <SushiAI/vision/detect/anchor/anchor_size.hpp>
#include <SushiAI/vision/detect/anchor/anchor_task.hpp>
#include <SushiAI/vision/detect/anchor/head_training_section.hpp>
#include <SushiAI/vision/detect/anchor/assignment_thresholds.hpp>
#include <SushiAI/vision/detect/anchor/head_assignment.hpp>
#include <SushiAI/vision/detect/anchor/head_cost.hpp>
#include <SushiAI/vision/detect/anchor/head_decode.hpp>
#include <SushiAI/vision/detect/anchor/head_delta.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/detect/anchor/head_training_options.hpp>
#include <SushiAI/vision/detect/anchor/seeded_sequence.hpp>
#include <SushiAI/vision/detect/suppression_criterion.hpp>

#include <SushiAI/vision/importers/darknet_config.hpp>
#include <SushiAI/vision/importers/darknet_fold.hpp>
#include <SushiAI/vision/importers/darknet_import.hpp>
#include <SushiAI/vision/importers/ultralytics_checkpoint.hpp>
#include <SushiAI/vision/importers/ultralytics_model.hpp>
#include <SushiAI/vision/importers/ultralytics_tensors.hpp>
#include <SushiAI/vision/importers/ultralytics_import.hpp>
#include <SushiAI/vision/importers/darknet_model.hpp>
#include <SushiAI/vision/importers/darknet_recipe.hpp>
#include <SushiAI/vision/importers/darknet_store.hpp>
#include <SushiAI/vision/importers/darknet_tensors.hpp>
#include <SushiAI/vision/importers/darknet_training.hpp>
#include <SushiAI/vision/importers/darknet_weights.hpp>

#include <SushiAI/vision/training/anchor_objective.hpp>
#include <SushiAI/vision/training/anchor_training_step.hpp>
#include <SushiAI/vision/training/detection_step.hpp>
#include <SushiAI/vision/training/truth_from_roles.hpp>
#include <SushiAI/vision/training/anchor_objective_factory.hpp>
#include <SushiAI/vision/training/head_delta_loss.hpp>
#include <SushiAI/vision/detect/iou_gradient.hpp>
#include <SushiAI/vision/detect/batch_average_precision.hpp>
#include <SushiAI/vision/detect/float_order.hpp>
#include <SushiAI/vision/detect/anchor/anchor_plan.hpp>
#include <SushiAI/vision/detect/anchor/head_truth.hpp>
#include <SushiAI/vision/detect/anchor/assignment_section.hpp>
#include <SushiAI/vision/detect/anchor/shape_ratio_assignment.hpp>
#include <SushiAI/vision/detect/anchor/shape_ratio_delta.hpp>
#include <SushiAI/vision/detect/anchor/target_assignment.hpp>

#include <SushiAI/vision/blocks/segment_head.hpp>
#include <SushiAI/vision/blocks/c2f.hpp>
#include <SushiAI/vision/blocks/c3.hpp>
#include <SushiAI/vision/segment/confusion_matrix.hpp>
#include <SushiAI/vision/segment/fill_outline.hpp>
#include <SushiAI/vision/segment/ignore_index.hpp>
#include <SushiAI/vision/segment/intersection_over_union.hpp>
#include <SushiAI/vision/segment/pixel_accuracy.hpp>
#include <SushiAI/vision/segment/rasterise_outlines.hpp>
#include <SushiAI/vision/training/dice_objective.hpp>
#include <SushiAI/vision/training/dice_targets.hpp>
#include <SushiAI/vision/training/pixel_cross_entropy_objective.hpp>
#include <SushiAI/vision/training/pixel_extents.hpp>
#include <SushiAI/vision/training/pixel_labels.hpp>
#include <SushiAI/vision/training/pixel_losses.hpp>
#include <SushiAI/vision/training/pixel_targets.hpp>
#include <SushiAI/vision/training/segmentation_metrics.hpp>
#include <SushiAI/vision/training/anchor_bias_init.hpp>
#include <SushiAI/vision/training/anchor_head.hpp>
#include <SushiAI/vision/training/best_shape_head_delta_rule.hpp>
#include <SushiAI/vision/training/detection_run_check.hpp>
#include <SushiAI/vision/training/detection_truth_check.hpp>
#include <SushiAI/vision/training/distribution_expectation_graph.hpp>
#include <SushiAI/vision/training/distribution_focal_loss.hpp>
#include <SushiAI/vision/training/focal_tversky_objective.hpp>
#include <SushiAI/vision/training/free_assignment_stage.hpp>
#include <SushiAI/vision/training/free_batch_decoder.hpp>
#include <SushiAI/vision/training/free_bias_init.hpp>
#include <SushiAI/vision/training/free_branch_weights.hpp>
#include <SushiAI/vision/training/free_class_loss.hpp>
#include <SushiAI/vision/training/free_class_loss_choice.hpp>
#include <SushiAI/vision/training/free_detection_loss.hpp>
#include <SushiAI/vision/training/free_loss_gains.hpp>
#include <SushiAI/vision/training/free_loss_terms.hpp>
#include <SushiAI/vision/training/free_model_facts.hpp>
#include <SushiAI/vision/training/free_objective.hpp>
#include <SushiAI/vision/training/free_objective_factory.hpp>
#include <SushiAI/vision/training/free_device_assignment.hpp>
#include <SushiAI/vision/training/free_host_assignment.hpp>
#include <SushiAI/vision/training/host_assignment.hpp>
#include <SushiAI/vision/training/step_losses.hpp>
#include <SushiAI/vision/training/target_assignment.hpp>
#include <SushiAI/vision/training/two_pass_detection_step.hpp>
#include <SushiAI/vision/training/head_delta_rule.hpp>
#include <SushiAI/vision/training/head_delta_rule_choice.hpp>
#include <SushiAI/vision/training/shape_ratio_head_delta_rule.hpp>
#include <SushiAI/vision/training/multi_scale_section.hpp>
#include <SushiAI/vision/training/box_overlap_graph.hpp>
#include <SushiAI/vision/training/yolox_detection_loss.hpp>
#include <SushiAI/vision/training/yolox_host_assignment.hpp>
#include <SushiAI/vision/training/yolox_loss_settings.hpp>
#include <SushiAI/vision/training/yolox_loss_terms.hpp>
#include <SushiAI/vision/training/yolox_model_facts.hpp>
#include <SushiAI/vision/training/yolox_objective.hpp>
#include <SushiAI/vision/training/yolox_objective_factory.hpp>

#include <SushiAI/vision/datasets/augment_pipeline.hpp>
#include <SushiAI/vision/datasets/darknet_pipeline.hpp>
#include <SushiAI/vision/datasets/fit_pipeline.hpp>
#include <SushiAI/vision/datasets/pipeline_table.hpp>
#include <SushiAI/vision/datasets/polygon_mask.hpp>
#include <SushiAI/vision/datasets/sample_cache.hpp>
#include <SushiAI/vision/datasets/sample_pipeline.hpp>
#include <SushiAI/vision/datasets/in_memory_sample_pipeline.hpp>
#include <SushiAI/vision/datasets/in_memory_collator.hpp>
#include <SushiAI/vision/datasets/byte_sink.hpp>
#include <SushiAI/vision/datasets/byte_source.hpp>
#include <SushiAI/vision/imaging/affine_nearest.hpp>
#include <SushiAI/vision/imaging/in_memory_mask_source.hpp>
#include <SushiAI/vision/imaging/in_memory_partner_source.hpp>
#include <SushiAI/vision/imaging/in_memory_sample_source.hpp>
#include <SushiAI/vision/blocks/decoupled_head.hpp>
#include <SushiAI/vision/blocks/focus.hpp>
#include <SushiAI/vision/detect/suppression_section.hpp>
#include <SushiAI/vision/detect/yolox/yolox_decode.hpp>
#include <SushiAI/vision/detect/yolox/simota_assigner.hpp>
#include <SushiAI/vision/detect/yolox/simota_config.hpp>
#include <SushiAI/vision/detect/yolox/yolox_anchors.hpp>
#include <SushiAI/vision/detect/yolox/yolox_head_contract.hpp>
#include <SushiAI/vision/detect/yolox/yolox_layout.hpp>
#include <SushiAI/vision/detect/yolox/yolox_target_leaves.hpp>
#include <SushiAI/vision/detect/yolox/yolox_task.hpp>
#include <SushiAI/vision/importers/caffe_import.hpp>
#include <SushiAI/vision/importers/onnx_import.hpp>
#include <SushiAI/vision/exporters/caffe_export.hpp>
#include <SushiAI/vision/exporters/darknet_export.hpp>
#include <SushiAI/vision/exporters/onnx_export.hpp>
#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>
#include <SushiAI/vision/inference/detection.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>
#include <SushiAI/vision/inference/detection_decoder_registry.hpp>
#include <SushiAI/vision/inference/detection_session.hpp>
#include <SushiAI/vision/inference/frame_view.hpp>
#include <SushiAI/vision/inference/free_detection_decoder.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>
#include <SushiAI/vision/inference/image_preprocessor.hpp>
#include <SushiAI/vision/inference/step_views.hpp>
#include <SushiAI/vision/inference/test_time_augmentation.hpp>
#include <SushiAI/vision/inference/tta_config.hpp>
#include <SushiAI/vision/inference/view_detector.hpp>
#include <SushiAI/vision/inference/view_scorer.hpp>
#include <SushiAI/vision/inference/view_transform.hpp>
#include <SushiAI/vision/inference/yolox_detection_decoder.hpp>
