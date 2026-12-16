/**************************************************************************/
/* yolox_detection_decoder.hpp                                            */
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
 * @file yolox_detection_decoder.hpp
 * @brief Declares YoloxDetectionDecoder for `yolox_detection` models.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/vision/detect/yolox/yolox_decode.hpp>
#include <SushiAI/vision/detect/yolox/yolox_task.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>

namespace SushiAI::Vision::Inference
{
    /** @brief Decodes YOLOX decoupled heads with configurable suppression class mode. */
    class YoloxDetectionDecoder final : public DetectionDecoder
    {
        public:
            /** @brief Binds every level's classes, boxes and objectness outputs to @p readback. */
            [[nodiscard]] Status bind(const Config::ModelSpec& model,
                                      SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::int64_t batch_size,
                                      HostReadback& readback) noexcept override;

            /** @brief Decodes bound levels and runs NMS honouring @p options. */
            [[nodiscard]] Status decode_raw(
                const DetectOptions& options,
                std::vector<std::vector<float>>& detections) noexcept override;

            /** @brief Returns the task's score threshold. */
            [[nodiscard]] float default_score_threshold() const noexcept override
            {
                return task_.score_threshold;
            }

            /** @brief Returns the task's suppression threshold. */
            [[nodiscard]] float default_suppression_threshold() const noexcept override
            {
                return task_.suppression.threshold;
            }

            /** @brief Returns "<levels> levels, <classes> classes". */
            [[nodiscard]] std::string summary() const override;

        private:
            Detect::Yolox::YoloxTask task_{};              /**< Parsed YOLOX task definition. */
            std::vector<Detect::Yolox::YoloxLevel> levels_; /**< Bound level views. */
            std::int64_t batch_size_ = 0;                  /**< Bound batch size. */
            std::int64_t classes_ = 0;                     /**< Bound class count. */
            Detect::Yolox::YoloxDecoded decoded_;          /**< Reusable decoded buffer. */
    };

    /** @brief Allocates a YoloxDetectionDecoder. */
    [[nodiscard]] std::unique_ptr<DetectionDecoder> make_yolox_detection_decoder();

} // namespace SushiAI::Vision::Inference
