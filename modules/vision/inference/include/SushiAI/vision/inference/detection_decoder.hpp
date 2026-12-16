/**************************************************************************/
/* detection_decoder.hpp                                                  */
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
 * @file detection_decoder.hpp
 * @brief Declares the DetectionDecoder interface implemented per detection head family.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/vision/inference/detection.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>

namespace SushiAI::Vision::Inference
{
    /**
     * @brief Binds the outputs of one detection head family and decodes batches into `[n, 6]`
     *        fitted-pixel detection rows.
     */
    class DetectionDecoder
    {
        public:
            /** @brief Releases decoder resources. */
            virtual ~DetectionDecoder() = default;

            /**
             * @brief Validates @p model's task section and binds its published outputs to
             *        @p readback for batches of @p batch_size images.
             * @return Success, or InvalidDescription when outputs or task fields do not match.
             */
            [[nodiscard]] virtual Status bind(
                const Config::ModelSpec& model,
                SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                const Train::EvaluationStep& step, std::int64_t batch_size,
                HostReadback& readback) noexcept = 0;

            /**
             * @brief Decodes the host buffers refreshed in HostReadback into one `[n, 6]` vector
             *        per image (x1, y1, x2, y2, score, class_id) in fitted network pixels.
             * @pre bind() succeeded and HostReadback::refresh() was called for the current step.
             */
            [[nodiscard]] virtual Status decode_raw(
                const DetectOptions& options,
                std::vector<std::vector<float>>& detections) noexcept = 0;

            /** @brief Returns the task's default detection score threshold. */
            [[nodiscard]] virtual float default_score_threshold() const noexcept = 0;

            /** @brief Returns the task's default suppression threshold. */
            [[nodiscard]] virtual float default_suppression_threshold() const noexcept = 0;

            /** @brief Returns a concise one-line description of the bound head geometry. */
            [[nodiscard]] virtual std::string summary() const = 0;
    };

} // namespace SushiAI::Vision::Inference
