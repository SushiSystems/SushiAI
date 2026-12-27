/**************************************************************************/
/* target_leaves.cpp                                                      */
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
 * @file target_leaves.cpp
 * @brief Implements the arrays the anchor-free loss reads from an assignment.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/target_leaves.md
 */

#include <SushiAI/vision/detect/free/target_leaves.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/free/anchors.hpp>
#include <SushiAI/vision/detect/free/box_coding.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        namespace
        {
            /** @brief Returns InvalidDescription unless @p inputs describe @p anchors anchors. */
            [[nodiscard]] Status check_geometry(const TargetLeafInputs& inputs,
                                                std::int64_t anchors) noexcept
            {
                const std::size_t count = static_cast<std::size_t>(anchors);
                SA_FAIL_IF(inputs.anchor_points.size() != count * K_POINT_VALUES
                               || inputs.strides.size() != count,
                           StatusCode::InvalidDescription,
                           "the loss leaves take [{}, 2] anchor points and [{}] strides; got {} "
                           "and {} values",
                           count, count, inputs.anchor_points.size(), inputs.strides.size());
                SA_FAIL_IF(!(inputs.image_height > 0.0f) || !(inputs.image_width > 0.0f),
                           StatusCode::InvalidDescription,
                           "the loss leaves take a positive image size; got height {} and width {}",
                           inputs.image_height, inputs.image_width);
                return Status();
            }

            /** @brief Fills @p boxes with K_SAFE_BOX in each of @p rows rows. */
            void fill_safe_boxes(std::vector<float>& boxes, std::size_t rows)
            {
                boxes.resize(rows * K_BOX_VALUES);
                for (std::size_t value = 0; value < boxes.size(); ++value)
                    boxes[value] = K_SAFE_BOX[value % K_BOX_VALUES];
            }

            /** @brief Sizes every leaf for @p rows rows, none of them assigned. */
            void clear_leaves(TargetLeaves& leaves, std::size_t rows)
            {
                leaves.box_mask.assign(rows * K_BOX_VALUES, 0.0f);
                leaves.weight.assign(rows, 0.0f);
                leaves.normalized_weight.assign(rows, 0.0f);
                leaves.target_distances.assign(rows * K_BOX_VALUES, 0.0f);
                leaves.l1_scale.assign(rows * K_BOX_VALUES, 0.0f);
                fill_safe_boxes(leaves.target_boxes, rows);
                fill_safe_boxes(leaves.safe_boxes, rows);
            }

            /** @brief Fills the weight of every row and the sum the loss divides by. */
            void weigh_rows(const Assignment& assignment, TargetLeaves& leaves) noexcept
            {
                double total = 0.0;
                const float* scores = assignment.target_scores.data();
                for (float& weight : leaves.weight)
                {
                    const double sum =
                        std::accumulate(scores, scores + assignment.num_classes, 0.0);
                    weight = static_cast<float>(sum);
                    total += sum;
                    scores += assignment.num_classes;
                }

                const float divisor = std::max(static_cast<float>(total), K_MIN_TARGET_SCORES_SUM);
                leaves.target_scores_sum[0] = divisor;
                for (std::size_t row = 0; row < leaves.weight.size(); ++row)
                    leaves.normalized_weight[row] = leaves.weight[row] / divisor;
            }

            /** @brief Fills the box leaves of the foreground row @p row, held by @p anchor. */
            void write_foreground(const Assignment& assignment, const TargetLeafInputs& inputs,
                                  std::size_t row, std::size_t anchor,
                                  TargetLeaves& leaves) noexcept
            {
                const float stride = inputs.strides[anchor];
                const std::size_t first = row * K_BOX_VALUES;
                float* const box = leaves.target_boxes.data() + first;
                for (std::size_t value = 0; value < K_BOX_VALUES; ++value)
                {
                    const float side = value % 2 == 0 ? inputs.image_width : inputs.image_height;
                    box[value] = assignment.target_boxes[first + value] / stride;
                    leaves.box_mask[first + value] = 1.0f;
                    leaves.l1_scale[first + value] = stride / side
                                                   / static_cast<float>(K_BOX_VALUES)
                                                   * leaves.normalized_weight[row];
                }
                encode_distances(
                    {inputs.anchor_points.data() + anchor * K_POINT_VALUES, K_POINT_VALUES},
                    {box, K_BOX_VALUES}, {leaves.target_distances.data() + first, K_BOX_VALUES});
            }
        } // namespace

        Status build_target_leaves(const Assignment& assignment, const TargetLeafInputs& inputs,
                                   TargetLeaves& leaves) noexcept
        {
            SA_TRY(check_geometry(inputs, assignment.anchors));

            const std::size_t rows = assignment.foreground_mask.size();
            clear_leaves(leaves, rows);
            weigh_rows(assignment, leaves);
            for (std::size_t row = 0; row < rows; ++row)
            {
                if (assignment.foreground_mask[row] != 0)
                    write_foreground(assignment, inputs, row,
                                     row % static_cast<std::size_t>(assignment.anchors), leaves);
            }
            return Status();
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
