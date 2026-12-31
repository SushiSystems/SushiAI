/**************************************************************************/
/* detections_topk.hpp                                                    */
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
 * @file detections_topk.hpp
 * @brief Declares the top-k postprocess of the one-to-one head.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/detect/labelled_boxes.hpp>
#include <SushiAI/vision/detect/prediction_shape.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        /**
         * @brief Returns the rows per image the top-k postprocess writes: min(limit, A).
         * @param max_detections Limit on rows per image; validation passes K_MAX_DETECTIONS.
         * @return The count, or InvalidDescription for an extent or a limit below 1.
         */
        [[nodiscard]] Result<std::int64_t> count_top_detections(
            const PredictionShape& shape, std::int64_t max_detections) noexcept;

        /**
         * @brief Writes the highest-scoring anchor and class pairs of each image as detections.
         * @param boxes `[B, A, 4]` x1 y1 x2 y2; @p scores `[B, A, C]` probabilities, no NaN.
         * @param max_detections Limit on rows per image; validation passes K_MAX_DETECTIONS.
         * @param detections Receives `[B, k, 6]`, highest score first, k from count_top_detections.
         * @return InvalidDescription for an extent or a limit below 1, or for a span that
         *         does not hold the size the shape and the limit give.
         */
        [[nodiscard]] Status select_top_detections(SushiRuntime::span<const float> boxes,
                                                   SushiRuntime::span<const float> scores,
                                                   const PredictionShape& shape,
                                                   std::int64_t max_detections,
                                                   SushiRuntime::span<float> detections) noexcept;

        /**
         * @brief Writes the highest-scoring rows of each image as detections, best first.
         * @param rows Any number of rows per image; equal scores keep their order here.
         * @param max_detections Limit on rows per image; validation passes K_MAX_DETECTIONS.
         * @param detections Receives one `[n, 6]` array per image.
         * @return InvalidDescription for a limit below 1, or for @p rows whose counts do not
         *         give its arrays.
         */
        [[nodiscard]] Status select_top_detections(
            const LabelledBoxes& rows, std::int64_t max_detections,
            std::vector<std::vector<float>>& detections) noexcept;

        /**
         * @brief Writes each image's rows of @p detections whose score exceeds the threshold.
         * @param detections `[B, k, 6]` as select_top_detections writes them.
         * @param batch Images, B.
         * @param kept Receives one `[n, 6]` array per image, rows in their order in @p detections.
         * @pre k is at most the row limit of the metric the rows go to.
         * @return InvalidDescription for a batch that does not divide the rows, or a bad threshold.
         */
        [[nodiscard]] Status keep_confident_detections(
            SushiRuntime::span<const float> detections, std::int64_t batch,
            float confidence_threshold, std::vector<std::vector<float>>& kept) noexcept;

    } // namespace Vision::Detect
} // namespace SushiAI
