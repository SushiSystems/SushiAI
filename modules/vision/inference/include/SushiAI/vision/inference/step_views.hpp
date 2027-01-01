/**************************************************************************/
/* step_views.hpp                                                         */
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
 * @file step_views.hpp
 * @brief Declares the view detectors and scorers that run a model compiled at one input size.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/inference/detection.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>
#include <SushiAI/vision/inference/view_detector.hpp>
#include <SushiAI/vision/inference/view_scorer.hpp>

namespace SushiAI
{
    namespace Graph
    {
        class PrecisionPolicy;
    }

    namespace Vision::Inference
    {
        /** @brief Names what a view of a model is traced and run from; each outlives the view. */
        struct ViewModel
        {
            ExecutionBackend& backend;     /**< Compiles and runs the view. */
            NN::ModelGraph& graph;         /**< The built model, traced at the view's size. */
            const NN::ModelState& state;   /**< The loaded weights every view reads. */
            const Config::ModelSpec& spec; /**< The model file; its input is float32. */
            std::int64_t batch = 1;        /**< Images of one run. */

            /** @brief The policy of the forward pass, read by the call; null keeps float32. */
            const Graph::PrecisionPolicy* precision = nullptr;
        };

        /**
         * @brief Compiles @p model at @p size and binds @p decoder to its outputs.
         * @param options The thresholds each view decodes with.
         * @return InvalidDescription for a model that does not read float32 [height, width,
         *         channels], or the failure of the trace, of the step or of the binding.
         */
        [[nodiscard]] Result<std::unique_ptr<ViewDetector>> make_step_view_detector(
            const ViewModel& model, Imaging::ImageSize size,
            std::unique_ptr<DetectionDecoder> decoder, const DetectOptions& options) noexcept;

        /**
         * @brief Compiles @p model at @p size and reads the logits of its output @p output.
         * @return InvalidDescription for a model that does not read float32 [height, width,
         *         channels] or an output of rank other than 2 or 4, or the failure of the trace,
         *         of the step or of the lookup.
         */
        [[nodiscard]] Result<std::unique_ptr<ViewScorer>> make_step_view_scorer(
            const ViewModel& model, Imaging::ImageSize size, std::string_view output) noexcept;

    } // namespace Vision::Inference
} // namespace SushiAI
