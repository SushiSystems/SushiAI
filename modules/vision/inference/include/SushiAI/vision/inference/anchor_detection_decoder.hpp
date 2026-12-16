/**************************************************************************/
/* anchor_detection_decoder.hpp                                           */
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
 * @file anchor_detection_decoder.hpp
 * @brief Declares AnchorDetectionDecoder for `anchor_detection` models.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/detect/anchor/anchor_task.hpp>
#include <SushiAI/vision/detect/anchor/head_decode.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>

namespace SushiAI::Vision::Inference
{
    /** @brief Default score threshold for anchor-box detection models. */
    inline constexpr float K_ANCHOR_DEFAULT_SCORE_THRESHOLD = 0.25f;

    /** @brief Default suppression threshold for anchor-box detection models. */
    inline constexpr float K_ANCHOR_DEFAULT_SUPPRESSION_THRESHOLD = 0.45f;

    /** @brief Decodes Darknet and YOLOv5-style anchored detection heads. */
    class AnchorDetectionDecoder final : public DetectionDecoder
    {
        public:
            /** @brief Binds each anchor head output to @p readback. */
            [[nodiscard]] Status bind(const Config::ModelSpec& model,
                                      SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::int64_t batch_size,
                                      HostReadback& readback) noexcept override;

            /** @brief Decodes all bound anchor heads and runs NMS with @p options. */
            [[nodiscard]] Status decode_raw(
                const DetectOptions& options,
                std::vector<std::vector<float>>& detections) noexcept override;

            /** @brief Returns K_ANCHOR_DEFAULT_SCORE_THRESHOLD. */
            [[nodiscard]] float default_score_threshold() const noexcept override
            {
                return K_ANCHOR_DEFAULT_SCORE_THRESHOLD;
            }

            /** @brief Returns K_ANCHOR_DEFAULT_SUPPRESSION_THRESHOLD. */
            [[nodiscard]] float default_suppression_threshold() const noexcept override
            {
                return K_ANCHOR_DEFAULT_SUPPRESSION_THRESHOLD;
            }

            /** @brief Returns "<heads> heads, <classes> classes". */
            [[nodiscard]] std::string summary() const override;

        private:
            /** @brief Holds one bound anchor head and its host span. */
            struct BoundHead
            {
                SushiRuntime::span<const float> values;  /**< Host copy of `[B, H, W, A*(5+C)]`. */
                Detect::Anchor::HeadShape shape{};       /**< Batch and grid shape. */
                std::size_t rows = 0;                    /**< Decoded rows per image. */
            };

            Detect::Anchor::AnchorTask task_{}; /**< Parsed anchor task definition. */
            Shape input_shape_{};               /**< Model `[H, W, C]` input shape. */
            std::int64_t batch_size_ = 0;       /**< Bound batch size. */
            std::size_t total_rows_ = 0;        /**< Sum of rows across all heads. */
            std::vector<BoundHead> heads_;      /**< Bound heads in task order. */
            std::vector<float> boxes_;          /**< Reusable `[B, total_rows, 4]` buffer. */
            std::vector<float> scores_;         /**< Reusable `[B, total_rows, C]` buffer. */
            std::vector<float> head_boxes_;     /**< Scratch buffer for one head's boxes. */
            std::vector<float> head_scores_;    /**< Scratch buffer for one head's scores. */
    };

    /** @brief Allocates an AnchorDetectionDecoder. */
    [[nodiscard]] std::unique_ptr<DetectionDecoder> make_anchor_detection_decoder();

} // namespace SushiAI::Vision::Inference
