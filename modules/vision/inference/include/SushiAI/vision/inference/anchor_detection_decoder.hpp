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

#include <SushiAI/vision/detect/anchor/anchor_task.hpp>
#include <SushiAI/vision/detect/labelled_boxes.hpp>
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
            /** @brief Returns the stage that decodes every anchor slot on the device. */
            [[nodiscard]] Result<std::unique_ptr<Train::OutputStage>> make_output_stage(
                const Config::ModelSpec& model) const noexcept override;

            /** @brief Binds the decoded slots of each head to @p readback. */
            [[nodiscard]] Status bind(const Config::ModelSpec& model,
                                      SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::int64_t batch_size,
                                      HostReadback& readback) noexcept override;

            /** @brief Keeps every class above the floor and runs NMS with @p options. */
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
            /** @brief Views the host copies of one decoded anchor slot, one row per cell. */
            struct BoundSlot
            {
                SushiRuntime::span<const float> boxes;  /**< `[B * cells, 4]` in pixels. */
                SushiRuntime::span<const float> scores; /**< `[B * cells, C]`. */
                SushiRuntime::span<const float> best;   /**< `[B * cells]` largest scores. */
            };

            /** @brief Binds slot @p slot of the head that publishes @p output. */
            [[nodiscard]] static Result<BoundSlot> bind_slot(const Train::EvaluationStep& step,
                                                             const std::string& output,
                                                             std::size_t slot,
                                                             HostReadback& readback);

            /** @brief Appends every class above @p floor of the cells of one head and image. */
            void collect_head(const std::vector<BoundSlot>& slots, std::size_t image,
                              float floor);

            Detect::Anchor::AnchorTask task_{}; /**< Parsed anchor task definition. */
            std::size_t batch_size_ = 0;        /**< Bound batch size. */

            /// @brief The slots of each head, in task order.
            std::vector<std::vector<BoundSlot>> heads_;

            /// @brief The rows above the floor, kept for their storage.
            Detect::LabelledBoxes rows_;
    };

    /** @brief Allocates an AnchorDetectionDecoder. */
    [[nodiscard]] std::unique_ptr<DetectionDecoder> make_anchor_detection_decoder();

} // namespace SushiAI::Vision::Inference
