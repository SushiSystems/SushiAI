/**************************************************************************/
/* detector_files.hpp                                                     */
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
 * @file detector_files.hpp
 * @brief Writes the model file and the checkpoint of a small anchor detector.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>
#include <fstream>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layer_registry.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/vision/registration/registration.hpp>

namespace SushiAI
{
    namespace Test
    {
        /** @brief Holds an anchor detector of one head over 16 by 16 RGB frames. */
        inline constexpr const char* K_DETECTOR_MODEL = R"({
            "format_version": 2,
            "input": { "shape": [16, 16, 3] },
            "layers": [
                { "type": "conv2d", "filters": 8, "kernel": 3, "stride": 2, "padding": 1,
                  "use_bias": true },
                { "type": "leaky_relu", "slope": 0.1 },
                { "type": "conv2d", "filters": 14, "kernel": 1, "stride": 1, "padding": 0,
                  "use_bias": true }
            ],
            "outputs": [ { "node": 2, "port": "output", "name": "head.0" } ],
            "task": {
                "type": "anchor_detection", "classes": 2,
                "anchors": [[0.25, 0.25], [0.5, 0.5]],
                "heads": [ { "output": "head.0", "anchors": [0, 1], "coding": "logit",
                             "scale_xy": 1.0 } ],
                "suppression": { "criterion": "iou" }
            }
        })";

        /**
         * @brief Writes K_DETECTOR_MODEL to @p model_path and drawn weights, those of the head
         *        included, to @p weights_path.
         */
        inline Status write_detector(ExecutionBackend& backend,
                                     const std::filesystem::path& model_path,
                                     const std::filesystem::path& weights_path)
        {
            std::filesystem::create_directories(model_path.parent_path());
            std::ofstream(model_path) << K_DETECTOR_MODEL;
            SA_TRY_ASSIGN(const Config::ModelSpec spec, Config::load_model(model_path));
            NN::NodeRegistry nodes;
            SA_TRY(NN::register_layers(nodes));
            SA_TRY(Vision::register_nodes(nodes));
            SA_TRY_ASSIGN(NN::ModelGraph model, NN::build_model(nodes, spec));
            SA_TRY_ASSIGN(const Shape batch, Train::batch_shape(1, spec.input_shape));
            SA_TRY_ASSIGN(const Train::TracedStep traced,
                          Train::build_evaluation_graph(model, batch, Train::GraphOptions{}));
            SA_TRY_ASSIGN(NN::ModelState state,
                          NN::ModelState::create(backend.engine(), model));
            NN::InitPolicy policy;
            policy.zero_final_layer = false;
            SA_TRY(NN::initialize(backend, state, policy));
            return IO::save_checkpoint(weights_path, state);
        }
    } // namespace Test
} // namespace SushiAI
