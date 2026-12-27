/**************************************************************************/
/* yolox_target_leaves.cpp                                                */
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
 * @file yolox_target_leaves.cpp
 * @brief Implements the arrays the YOLOX loss reads, built from one assignment.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/yolox_target_leaves.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        namespace
        {
            /** @brief Holds the values of a grid position: column then row. */
            constexpr std::size_t K_POINT_VALUES = 2;

            /** @brief Holds what keeps the logarithm of a side in cells finite. */
            constexpr float K_SIDE_EPSILON = 1e-8f;

            /** @brief Holds the target box of an unmatched cell, which has an area. */
            constexpr float K_UNIT_BOX[K_BOX_VALUES] = {0.0f, 0.0f, 1.0f, 1.0f};

            /** @brief Returns InvalidDescription unless an assignment fits its own extents. */
            [[nodiscard]] Status check_assignment(const Assignment& assignment) noexcept
            {
                SA_FAIL_IF(assignment.batch < 1 || assignment.anchors < 1
                               || assignment.num_classes < 1,
                           StatusCode::InvalidDescription,
                           "the YOLOX leaves take an assignment of images, cells and classes; got "
                           "{}, {} and {}",
                           assignment.batch, assignment.anchors, assignment.num_classes);

                const auto rows = static_cast<std::size_t>(assignment.batch * assignment.anchors);
                const auto classes = static_cast<std::size_t>(assignment.num_classes);
                SA_FAIL_IF(assignment.foreground_mask.size() != rows
                               || assignment.target_boxes.size() != rows * K_BOX_VALUES
                               || assignment.target_scores.size() != rows * classes,
                           StatusCode::InvalidDescription,
                           "an assignment of {} rows and {} classes holds {} flags, {} box values "
                           "and {} scores",
                           rows, classes, assignment.foreground_mask.size(),
                           assignment.target_boxes.size(), assignment.target_scores.size());

                return Status();
            }

            /** @brief Returns InvalidDescription unless the cells and weights fit @p assignment. */
            [[nodiscard]] Status check_extents(const Assignment& assignment,
                                               const YoloxAnchors& anchors,
                                               std::size_t weights) noexcept
            {
                const auto cells = static_cast<std::size_t>(assignment.anchors);
                SA_FAIL_IF(anchors.strides.size() != cells
                               || anchors.grid.size() != cells * K_POINT_VALUES,
                           StatusCode::InvalidDescription,
                           "an assignment over {} cells does not fit {} strides and {} position "
                           "values",
                           cells, anchors.strides.size(), anchors.grid.size());
                SA_FAIL_IF(weights != 0 && weights != static_cast<std::size_t>(assignment.batch),
                           StatusCode::InvalidDescription,
                           "{} images take one weight each or none; got {}", assignment.batch,
                           weights);

                return Status();
            }

            /** @brief Sizes every leaf for @p rows cells, none of them matched. */
            void clear_leaves(YoloxTargetLeaves& leaves, std::size_t rows, std::size_t classes)
            {
                leaves.grid.assign(rows * K_POINT_VALUES, 0.0f);
                leaves.box_mask.assign(rows * K_BOX_VALUES, 0.0f);
                leaves.box_targets.resize(rows * K_BOX_VALUES);
                leaves.box_weights.assign(rows, 0.0f);
                leaves.objectness_targets.assign(rows, 0.0f);
                leaves.objectness_weights.assign(rows, 0.0f);
                leaves.class_targets.assign(rows * classes, 0.0f);
                leaves.class_weights.assign(rows * classes, 0.0f);
                leaves.l1_targets.assign(rows * K_BOX_VALUES, 0.0f);
                leaves.l1_weights.assign(rows * K_BOX_VALUES, 0.0f);

                for (std::size_t row = 0; row < rows; ++row)
                    std::copy_n(K_UNIT_BOX, K_BOX_VALUES,
                                leaves.box_targets.data() + row * K_BOX_VALUES);
            }

            /** @brief Writes a box in cells as the raw outputs of @p cell that decode to it. */
            void code_box(const float* corners, const float* cell, float* coded) noexcept
            {
                xyxy_to_xywh({corners, K_BOX_VALUES}, {coded, K_BOX_VALUES});
                coded[0] -= cell[0];
                coded[1] -= cell[1];
                coded[2] = std::log(coded[2] + K_SIDE_EPSILON);
                coded[3] = std::log(coded[3] + K_SIDE_EPSILON);
            }

            /** @brief Fills the box, class and L1 leaves of the matched cell in row @p row. */
            void write_match(const Assignment& assignment, std::size_t row, float stride,
                             float weight, YoloxTargetLeaves& leaves) noexcept
            {
                const std::size_t first = row * K_BOX_VALUES;
                float* const corners = leaves.box_targets.data() + first;
                for (std::size_t side = 0; side < K_BOX_VALUES; ++side)
                    corners[side] = assignment.target_boxes[first + side] / stride;

                std::fill_n(leaves.box_mask.data() + first, K_BOX_VALUES, 1.0f);
                std::fill_n(leaves.l1_weights.data() + first, K_BOX_VALUES, weight);
                leaves.box_weights[row] = weight;
                leaves.objectness_targets[row] = 1.0f;
                code_box(corners, leaves.grid.data() + row * K_POINT_VALUES,
                         leaves.l1_targets.data() + first);

                const auto classes = static_cast<std::size_t>(assignment.num_classes);
                std::copy_n(assignment.target_scores.data() + row * classes, classes,
                            leaves.class_targets.data() + row * classes);
                std::fill_n(leaves.class_weights.data() + row * classes, classes, weight);
            }
        } // namespace

        Status build_yolox_target_leaves(const Assignment& assignment, const YoloxAnchors& anchors,
                                         SushiRuntime::span<const float> image_weights,
                                         YoloxTargetLeaves& leaves) noexcept
        {
            SA_TRY(check_assignment(assignment));
            SA_TRY(check_extents(assignment, anchors, image_weights.size()));

            const auto cells = static_cast<std::size_t>(assignment.anchors);
            const std::size_t rows = assignment.foreground_mask.size();
            clear_leaves(leaves, rows, static_cast<std::size_t>(assignment.num_classes));

            std::size_t matched = 0;
            for (std::size_t row = 0; row < rows; ++row)
            {
                const std::size_t cell = row % cells;
                const float weight = image_weights.empty() ? 1.0f : image_weights[row / cells];
                std::copy_n(anchors.grid.data() + cell * K_POINT_VALUES, K_POINT_VALUES,
                            leaves.grid.data() + row * K_POINT_VALUES);
                leaves.objectness_weights[row] = weight;
                if (assignment.foreground_mask[row] == 0)
                    continue;

                write_match(assignment, row, anchors.strides[cell], weight, leaves);
                ++matched;
            }

            leaves.foreground_count = static_cast<float>(std::max<std::size_t>(matched, 1));
            return Status();
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
