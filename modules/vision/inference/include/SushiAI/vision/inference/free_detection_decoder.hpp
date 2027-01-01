/**************************************************************************/
/* free_detection_decoder.hpp                                             */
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
 * @file free_detection_decoder.hpp
 * @brief Declares FreeDetectionDecoder for `anchor_free_detection` models.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/vision/detect/free/free_task.hpp>
#include <SushiAI/vision/inference/detection_decoder.hpp>

namespace SushiAI::Vision::Inference
{
    /**
     * @brief Decodes Ultralytics-style anchor-free heads (YOLOv8, YOLO11, YOLO26).
     *
     * A head that publishes a one-to-one copy is read from that copy, whose best rows are the
     * detections; the rows of any other head are suppressed.
     */
    class FreeDetectionDecoder final : public DetectionDecoder
    {
        public:
            /** @brief Constructs an unbound decoder. */
            FreeDetectionDecoder();

            /** @brief Releases internal decoder state. */
            ~FreeDetectionDecoder() override;

            /** @brief Returns the stage that decodes the levels of the head on the device. */
            [[nodiscard]] Result<std::unique_ptr<Train::OutputStage>> make_output_stage(
                const Config::ModelSpec& model) const noexcept override;

            /** @brief Binds the decoded levels, or the best rows of a one-to-one copy. */
            [[nodiscard]] Status bind(const Config::ModelSpec& model,
                                      SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::int64_t batch_size,
                                      HostReadback& readback) noexcept override;

            /**
             * @brief Suppresses the rows above the floor or, of a one-to-one copy, keeps the best
             *        ones, which reads no suppression threshold and class mode.
             * @return InvalidDescription for an output that is not finite, or for more detections
             *         of a one-to-one copy than K_MAX_DETECTIONS, the rows the stage chooses.
             */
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
                return task_.suppression_threshold;
            }

            /** @brief Returns the level count, the anchors of an image and the kind of head. */
            [[nodiscard]] std::string summary() const override;

        private:
            struct Impl;
            std::unique_ptr<Impl> impl_;        /**< Holds the bound outputs. */
            Detect::Free::FreeTask task_{};     /**< Parsed anchor-free task definition. */
    };

    /** @brief Allocates a FreeDetectionDecoder. */
    [[nodiscard]] std::unique_ptr<DetectionDecoder> make_free_detection_decoder();

} // namespace SushiAI::Vision::Inference
