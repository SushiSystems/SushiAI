/**************************************************************************/
/* yolox_target_leaves.cpp                                                */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/* Adapted from YOLOX 0.3.0, yolox/models/yolo_head.py:                   */
/* Copyright (c) Megvii Inc. All rights reserved.                         */
/* YOLOX is licensed under the Apache License, Version 2.0.               */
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
 * @file yolox_target_leaves.cpp
 * @brief Implements the arrays the YOLOX loss reads.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/yolox_target_leaves.hpp>

#include <cmath>
#include <cstddef>

#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        namespace
        {
            /** @brief Holds the epsilon YOLOX adds before the logarithm of an L1 target. */
            constexpr float K_L1_EPSILON = 1e-8f;

            /** @brief Sizes every array of @p leaves to @p rows cells and @p classes classes. */
            void clear(std::size_t rows, std::size_t classes, YoloxTargetLeaves& leaves)
            {
                leaves.grid.assign(rows * 2, 0.0f);
                leaves.box_mask.assign(rows * K_BOX_VALUES, 0.0f);
                leaves.box_targets.assign(rows * K_BOX_VALUES, 0.0f);
                leaves.box_weights.assign(rows, 0.0f);
                leaves.objectness_targets.assign(rows, 0.0f);
                leaves.objectness_weights.assign(rows, 0.0f);
                leaves.class_targets.assign(rows * classes, 0.0f);
                leaves.class_weights.assign(rows * classes, 0.0f);
                leaves.l1_targets.assign(rows * K_BOX_VALUES, 0.0f);
                leaves.l1_weights.assign(rows * K_BOX_VALUES, 0.0f);
            }

            /** @brief Writes the box and L1 targets of the matched cell @p row. */
            void write_boxes(const float* target, const float* grid, float stride,
                             std::size_t row, YoloxTargetLeaves& leaves) noexcept
            {
                float* const box = leaves.box_targets.data() + row * K_BOX_VALUES;
                for (std::size_t at = 0; at < K_BOX_VALUES; ++at)
                    box[at] = target[at] / stride;

                float* const l1 = leaves.l1_targets.data() + row * K_BOX_VALUES;
                l1[0] = (box[0] + box[2]) * 0.5f - grid[0];
                l1[1] = (box[1] + box[3]) * 0.5f - grid[1];
                l1[2] = std::log(box[2] - box[0] + K_L1_EPSILON);
                l1[3] = std::log(box[3] - box[1] + K_L1_EPSILON);
            }
        } // namespace

        Status build_yolox_target_leaves(const Assignment& assignment, const YoloxAnchors& anchors,
                                         SushiRuntime::span<const float> image_weights,
                                         YoloxTargetLeaves& leaves) noexcept
        {
            const std::size_t batch = static_cast<std::size_t>(assignment.batch);
            const std::size_t cells = static_cast<std::size_t>(assignment.anchors);
            const std::size_t classes = static_cast<std::size_t>(assignment.num_classes);
            const std::size_t rows = batch * cells;
            SA_FAIL_IF(anchors.strides.size() != cells || anchors.grid.size() != cells * 2
                           || assignment.foreground_mask.size() != rows
                           || assignment.target_boxes.size() != rows * K_BOX_VALUES
                           || assignment.target_scores.size() != rows * classes,
                       StatusCode::InvalidDescription,
                       "the YOLOX leaves of {} images need {} cells; the assignment and the cells "
                       "hold {} flags and {} strides",
                       batch, cells, assignment.foreground_mask.size(), anchors.strides.size());
            SA_FAIL_IF(!image_weights.empty() && image_weights.size() != batch,
                       StatusCode::InvalidDescription,
                       "the YOLOX leaves of {} images read one weight each; got {}", batch,
                       image_weights.size());

            clear(rows, classes, leaves);
            std::size_t matched = 0;
            for (std::size_t image = 0; image < batch; ++image)
            {
                const float weight = image_weights.empty() ? 1.0f : image_weights[image];
                for (std::size_t cell = 0; cell < cells; ++cell)
                {
                    const std::size_t row = image * cells + cell;
                    const float* const grid = anchors.grid.data() + cell * 2;
                    leaves.grid[row * 2] = grid[0];
                    leaves.grid[row * 2 + 1] = grid[1];
                    leaves.objectness_weights[row] = weight;

                    // A cell off the foreground holds a unit box, so no IoU divides by zero.
                    leaves.box_targets[row * K_BOX_VALUES + 2] = 1.0f;
                    leaves.box_targets[row * K_BOX_VALUES + 3] = 1.0f;
                    if (assignment.foreground_mask[row] == 0)
                        continue;

                    ++matched;
                    leaves.objectness_targets[row] = 1.0f;
                    leaves.box_weights[row] = weight;
                    for (std::size_t at = 0; at < K_BOX_VALUES; ++at)
                    {
                        leaves.box_mask[row * K_BOX_VALUES + at] = 1.0f;
                        leaves.l1_weights[row * K_BOX_VALUES + at] = weight;
                    }
                    for (std::size_t at = 0; at < classes; ++at)
                    {
                        leaves.class_targets[row * classes + at] =
                            assignment.target_scores[row * classes + at];
                        leaves.class_weights[row * classes + at] = weight;
                    }
                    write_boxes(assignment.target_boxes.data() + row * K_BOX_VALUES, grid,
                                anchors.strides[cell], row, leaves);
                }
            }

            leaves.foreground_count = static_cast<float>(matched > 0 ? matched : 1);
            return Status();
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
