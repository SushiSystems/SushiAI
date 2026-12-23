/**************************************************************************/
/* ground_truth.hpp                                                       */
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
 * @file ground_truth.hpp
 * @brief Declares the padded per-image ground truth a label assigner reads.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        /**
         * @brief Holds a batch's ground truth with every image padded to the same box count.
         * @see modules/vision/detect/README.md
         */
        struct GroundTruthBatch
        {
            std::int64_t batch = 0;           /**< Images, B. */
            std::int64_t max_boxes = 0;       /**< Rows per image, M: the largest box count. */
            std::vector<std::int64_t> labels; /**< `[B, M]` classes; 0 in a padding row. */
            std::vector<float> boxes;         /**< `[B, M, 4]` x1 y1 x2 y2 in pixels. */
            std::vector<std::uint8_t> valid;  /**< `[B, M]`; 1 where the row holds a box. */
            std::vector<float> weights;       /**< `[B]` loss weight of each image; empty: 1. */
        };

        /** @brief Holds a batch's label rows as a dataset gives them, one row per box. */
        struct GroundTruthRows
        {
            SushiRuntime::span<const std::int64_t> image_indices; /**< `[n]` image of each row. */
            SushiRuntime::span<const std::int64_t> classes;       /**< `[n]` class of each row. */
            SushiRuntime::span<const float> boxes;                /**< `[n, 4]` centre, size. */
        };

        /**
         * @brief Pads label rows into per-image arrays and converts the boxes to pixel corners.
         * @param batch Images in the batch.
         * @param image_width Input width in pixels; scales x and width.
         * @param image_height Input height in pixels; scales y and height.
         * @return InvalidDescription for a batch below 1, arrays of unequal row counts or a row
         *         that names an image outside the batch.
         */
        [[nodiscard]] Status pad_ground_truth(const GroundTruthRows& rows,
                                              std::int64_t batch,
                                              float image_width,
                                              float image_height,
                                              GroundTruthBatch& padded) noexcept;

        /**
         * @brief Multiplies every x of the boxes of @p truth by @p width_scale and every y by
         *        @p height_scale, which follows an input resized by the same factors.
         */
        void scale_boxes(GroundTruthBatch& truth, float width_scale, float height_scale) noexcept;

    } // namespace Vision::Detect
} // namespace SushiAI
