/**************************************************************************/
/* yolox_target_leaves.hpp                                                */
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
 * @file yolox_target_leaves.hpp
 * @brief Declares the arrays the YOLOX loss reads, built from one assignment.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/assignment.hpp>
#include <SushiAI/vision/detect/yolox/yolox_anchors.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        /**
         * @brief Holds the leaves of the YOLOX loss over every cell of a batch, `[B, A, *]`.
         *
         * A weight is the image's weight where the term reads a cell and 0 elsewhere, so the loss
         * sums weighted terms and divides by the foreground count.
         */
        struct YoloxTargetLeaves
        {
            std::vector<float> grid;               /**< `[B, A, 2]` column and row of the cell. */
            std::vector<float> box_mask;           /**< `[B, A, 4]` 1 on a matched cell. */
            std::vector<float> box_targets;        /**< `[B, A, 4]` x1 y1 x2 y2 in cells. */
            std::vector<float> box_weights;        /**< `[B, A, 1]` of the matched cells. */
            std::vector<float> objectness_targets; /**< `[B, A, 1]` 1 on a matched cell. */
            std::vector<float> objectness_weights; /**< `[B, A, 1]` of every cell. */
            std::vector<float> class_targets;      /**< `[B, A, C]` the matched box's IoU. */
            std::vector<float> class_weights;      /**< `[B, A, C]` of the matched cells. */
            std::vector<float> l1_targets;         /**< `[B, A, 4]` dx, dy, log width, log height. */
            std::vector<float> l1_weights;         /**< `[B, A, 4]` of the matched cells. */
            float foreground_count = 1.0f;         /**< Matched cells of the batch, at least 1. */
        };

        /**
         * @brief Builds the leaves of @p assignment over the cells of @p anchors.
         * @param anchors The cells the assigner saw, A of them.
         * @param image_weights `[B]` factor of each image's terms, or empty for 1.
         * @return InvalidDescription unless the arrays of @p assignment, @p anchors and
         *         @p image_weights agree on A and B.
         */
        [[nodiscard]] Status build_yolox_target_leaves(
            const Assignment& assignment, const YoloxAnchors& anchors,
            SushiRuntime::span<const float> image_weights, YoloxTargetLeaves& leaves) noexcept;

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
