/**************************************************************************/
/* registration.cpp                                                       */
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
 * @file registration.cpp
 * @brief Implements the vision registrations over the factories of the vision modules.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/registration/registration.hpp>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/io/exporter_registry.hpp>
#include <SushiAI/io/importer_registry.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/train/objective_registry.hpp>
#include <SushiAI/vision/blocks/bottleneck.hpp>
#include <SushiAI/vision/blocks/c2f.hpp>
#include <SushiAI/vision/blocks/c2psa.hpp>
#include <SushiAI/vision/blocks/c3.hpp>
#include <SushiAI/vision/blocks/c3k.hpp>
#include <SushiAI/vision/blocks/c3k2.hpp>
#include <SushiAI/vision/blocks/conv_norm.hpp>
#include <SushiAI/vision/blocks/convnext_block.hpp>
#include <SushiAI/vision/blocks/decoupled_head.hpp>
#include <SushiAI/vision/blocks/detect_head.hpp>
#include <SushiAI/vision/blocks/focus.hpp>
#include <SushiAI/vision/blocks/patch_embed.hpp>
#include <SushiAI/vision/blocks/segment_head.hpp>
#include <SushiAI/vision/blocks/sppf.hpp>
#include <SushiAI/vision/blocks/squeeze_excite.hpp>
#include <SushiAI/vision/blocks/token_pool.hpp>
#include <SushiAI/vision/blocks/vit_block.hpp>
#include <SushiAI/vision/datasets/mnist.hpp>
#include <SushiAI/vision/datasets/reader_section.hpp>
#include <SushiAI/vision/datasets/split_audit.hpp>
#include <SushiAI/vision/detect/anchor/head_training_section.hpp>
#include <SushiAI/vision/exporters/caffe_export.hpp>
#include <SushiAI/vision/exporters/darknet_export.hpp>
#include <SushiAI/vision/exporters/onnx_export.hpp>
#include <SushiAI/vision/importers/caffe_import.hpp>
#include <SushiAI/vision/importers/darknet_import.hpp>
#include <SushiAI/vision/importers/onnx_import.hpp>
#include <SushiAI/vision/importers/ultralytics_import.hpp>
#include <SushiAI/vision/training/anchor_objective_factory.hpp>
#include <SushiAI/vision/training/dice_objective.hpp>
#include <SushiAI/vision/training/focal_tversky_objective.hpp>
#include <SushiAI/vision/training/free_objective_factory.hpp>
#include <SushiAI/vision/training/pixel_cross_entropy_objective.hpp>
#include <SushiAI/vision/training/yolox_objective_factory.hpp>

namespace SushiAI::Vision
{
    Status register_nodes(NN::NodeRegistry& registry) noexcept
    {
        SA_TRY(registry.add(NN::NodeEntry{"conv", &Blocks::make_conv_node}));
        SA_TRY(registry.add(NN::NodeEntry{"bottleneck", &Blocks::make_bottleneck_node}));
        SA_TRY(registry.add(NN::NodeEntry{"c3k", &Blocks::make_c3k_node}));
        SA_TRY(registry.add(NN::NodeEntry{"c3k2", &Blocks::make_c3k2_node}));
        SA_TRY(registry.add(NN::NodeEntry{"c2f", &Blocks::make_c2f_node}));
        SA_TRY(registry.add(NN::NodeEntry{"c3", &Blocks::make_c3_node}));
        SA_TRY(registry.add(NN::NodeEntry{"sppf", &Blocks::make_sppf_node}));
        SA_TRY(registry.add(NN::NodeEntry{"c2psa", &Blocks::make_c2psa_node}));
        SA_TRY(registry.add(NN::NodeEntry{"detect", &Blocks::make_detect_node}));
        SA_TRY(registry.add(NN::NodeEntry{"segment_head", &Blocks::make_segment_head_node}));
        SA_TRY(registry.add(NN::NodeEntry{"focus", &Blocks::make_focus_node}));
        SA_TRY(registry.add(NN::NodeEntry{"decoupled_head", &Blocks::make_decoupled_head_node}));
        SA_TRY(registry.add(NN::NodeEntry{"patch_embed", &Blocks::make_patch_embed_node}));
        SA_TRY(registry.add(NN::NodeEntry{"vit_block", &Blocks::make_vit_block_node}));
        SA_TRY(registry.add(NN::NodeEntry{"token_pool", &Blocks::make_token_pool_node}));
        SA_TRY(registry.add(NN::NodeEntry{"convnext_block", &Blocks::make_convnext_block_node}));
        SA_TRY(registry.add(NN::NodeEntry{"squeeze_excite", &Blocks::make_squeeze_excite_node}));

        return Status();
    }

    Status register_datasets(Data::DatasetRegistry& registry) noexcept
    {
        SA_TRY(registry.add(Data::DatasetEntry{"mnist", &Datasets::make_mnist}));
        SA_TRY(registry.add(Data::DatasetEntry{Config::K_READER_DATA_TYPE,
                                               &Datasets::make_reader_dataset,
                                               &Datasets::audit_vision_split}));

        return Status();
    }

    Status register_objectives(Train::ObjectiveRegistry& registry) noexcept
    {
        SA_TRY(registry.add(Train::ObjectiveEntry{Detect::Anchor::K_ANCHOR_OBJECTIVE_TYPE,
                                                  &Training::make_anchor_objective}));
        SA_TRY(registry.add(Train::ObjectiveEntry{Training::K_FREE_OBJECTIVE_TYPE,
                                                  &Training::make_free_objective}));
        SA_TRY(registry.add(Train::ObjectiveEntry{Training::K_YOLOX_OBJECTIVE_TYPE,
                                                  &Training::make_yolox_objective}));
        SA_TRY(registry.add(
            Train::ObjectiveEntry{Training::K_PIXEL_CROSS_ENTROPY_TYPE,
                                  &Training::make_pixel_cross_entropy_objective}));
        SA_TRY(registry.add(Train::ObjectiveEntry{Training::K_DICE_TYPE,
                                                  &Training::make_dice_objective}));
        SA_TRY(registry.add(Train::ObjectiveEntry{Training::K_FOCAL_TVERSKY_TYPE,
                                                  &Training::make_focal_tversky_objective}));

        return Status();
    }

    Status register_importers(IO::ImporterRegistry& registry) noexcept
    {
        SA_TRY(registry.add(IO::ImporterEntry{Importers::K_DARKNET_FORMAT,
                                              &Importers::import_darknet_files}));
        SA_TRY(registry.add(IO::ImporterEntry{Importers::K_ULTRALYTICS_FORMAT,
                                              &Importers::import_ultralytics_files}));
        SA_TRY(registry.add(IO::ImporterEntry{Importers::K_ONNX_FORMAT,
                                              &Importers::import_onnx_files}));
        return registry.add(IO::ImporterEntry{Importers::K_CAFFE_FORMAT,
                                              &Importers::import_caffe_files});
    }

    Status register_exporters(IO::ExporterRegistry& registry) noexcept
    {
        SA_TRY(registry.add(IO::ExporterEntry{Exporters::K_ONNX_EXPORT_FORMAT,
                                              &Exporters::export_onnx_files}));
        SA_TRY(registry.add(IO::ExporterEntry{Exporters::K_ONNX_PRIMITIVE_EXPORT_FORMAT,
                                              &Exporters::export_onnx_primitive_files}));
        SA_TRY(registry.add(IO::ExporterEntry{Exporters::K_CAFFE_EXPORT_FORMAT,
                                              &Exporters::export_caffe_files}));
        SA_TRY(registry.add(IO::ExporterEntry{Exporters::K_DARKNET_EXPORT_FORMAT,
                                              &Exporters::export_darknet_files}));
        return Status();
    }

} // namespace SushiAI::Vision
