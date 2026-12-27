/**************************************************************************/
/* shape_ratio_assignment.cpp                                             */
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
 * @file shape_ratio_assignment.cpp
 * @brief Implements the assignment of truths to every anchor within a side ratio, with neighbours.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/anchor/shape_ratio_assignment.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/detect/anchor/anchor_layout.hpp>
#include <SushiAI/vision/detect/anchor/anchor_size.hpp>
#include <SushiAI/vision/detect/anchor/head_truth.hpp>

#include "truth_box.hpp"

namespace SushiAI
{
    namespace Vision::Detect::Anchor
    {
        namespace
        {
            using Detail::CentreBox;

            /** @brief Holds one truth's wish for a slot and how well the anchor suits it. */
            struct Claim
            {
                TargetAssignment record; /**< The slot and the box the truth would train. */
                float fit = 0.0f;        /**< Shape IoU of the truth with the slot's anchor. */
            };

            /** @brief Holds where a truth's centre lies along one axis of the grid. */
            struct AxisPlace
            {
                float centre = 0.0f;        /**< The centre in cells. */
                std::int64_t cell = 0;      /**< The cell that holds the centre. */
                std::int64_t neighbour = 0; /**< The cell taken beside it; itself for none. */
            };

            /** @brief Checks the head index and the grid of @p input against its layout. */
            Status validate_head_place(const AssignmentInput& input)
            {
                SA_TRY(validate_anchor_layout(*input.layout));

                const std::int64_t heads =
                    static_cast<std::int64_t>(input.layout->head_anchors.size());
                SA_FAIL_IF(input.head_index < 0 || input.head_index >= heads,
                           StatusCode::InvalidDescription,
                           "head {} is not among the layout's {} heads", input.head_index,
                           heads);
                SA_FAIL_IF(input.shape.height < 1 || input.shape.width < 1,
                           StatusCode::InvalidDescription,
                           "head {} holds no cell; its grid is {} by {}",
                           input.head_index, input.shape.height, input.shape.width);
                return Status();
            }

            /** @brief Returns the larger of a side over another and its inverse. */
            double measure_side_ratio(float side, float anchor) noexcept
            {
                const double truth_side = static_cast<double>(side);
                const double anchor_side = static_cast<double>(anchor);
                return std::max(truth_side / anchor_side, anchor_side / truth_side);
            }

            /** @brief Reports whether both side ratios of two sizes stay below @p limit. */
            bool is_within_ratio(AnchorSize size, AnchorSize anchor, float limit) noexcept
            {
                return std::max(measure_side_ratio(size.width, anchor.width),
                                measure_side_ratio(size.height, anchor.height)) <
                       static_cast<double>(limit);
            }

            /**
             * @brief Finds the cell of a centre along one axis and the neighbour it lies near.
             * @param position The centre as a fraction of the input, in [0, 1).
             * @param extent Cells of the grid along the axis.
             * @param reach Distance from a cell edge within which the cell beyond it is taken.
             */
            AxisPlace place_on_axis(float position, std::int64_t extent, float reach) noexcept
            {
                AxisPlace place;
                place.centre = position * static_cast<float>(extent);
                // A product that rounds up to the extent still lies in the last cell.
                place.cell = std::min(static_cast<std::int64_t>(place.centre), extent - 1);
                place.neighbour = place.cell;

                const float fraction = place.centre - static_cast<float>(place.cell);
                if (fraction < reach && place.cell > 0)
                    place.neighbour = place.cell - 1;
                if (fraction > 1.0f - reach && place.cell + 1 < extent)
                    place.neighbour = place.cell + 1;
                return place;
            }

            /** @brief Adds one claim per cell a truth takes on the slot @p base names. */
            void claim_cells(const Claim& base, const AxisPlace& across, const AxisPlace& down,
                             std::vector<Claim>& claims)
            {
                const auto claim_cell = [&](std::int64_t row, std::int64_t col)
                {
                    Claim claim = base;
                    claim.record.row = row;
                    claim.record.col = col;
                    claim.record.box_x = across.centre - static_cast<float>(col);
                    claim.record.box_y = down.centre - static_cast<float>(row);
                    claims.push_back(claim);
                };

                claim_cell(down.cell, across.cell);
                if (across.neighbour != across.cell)
                    claim_cell(down.cell, across.neighbour);
                if (down.neighbour != down.cell)
                    claim_cell(down.neighbour, across.cell);
            }

            /** @brief Adds the claims of one truth on every anchor of the head it fits. */
            void claim_slots(const AssignmentInput& input, const ShapeRatioOptions& options,
                             const CentreBox& box, const TargetAssignment& truth,
                             std::vector<Claim>& claims)
            {
                const std::vector<std::int64_t>& slots =
                    input.layout->head_anchors[static_cast<std::size_t>(input.head_index)];
                const AnchorSize size{box.width, box.height};
                const AxisPlace across =
                    place_on_axis(box.x, input.shape.width, options.neighbour_offset);
                const AxisPlace down =
                    place_on_axis(box.y, input.shape.height, options.neighbour_offset);

                Claim base;
                base.record = truth;
                base.record.box_width = box.width * static_cast<float>(input.shape.width);
                base.record.box_height = box.height * static_cast<float>(input.shape.height);
                for (std::size_t slot = 0; slot < slots.size(); ++slot)
                {
                    const AnchorSize anchor =
                        input.layout->anchors[static_cast<std::size_t>(slots[slot])];
                    if (!is_within_ratio(size, anchor, options.ratio_limit))
                        continue;

                    base.record.slot = static_cast<std::int64_t>(slot);
                    base.fit = shape_iou(size, anchor);
                    claim_cells(base, across, down, claims);
                }
            }

            /** @brief Returns what orders the slots of a batch: image, slot, row and column. */
            std::tuple<std::int64_t, std::int64_t, std::int64_t, std::int64_t> place_of(
                const TargetAssignment& record) noexcept
            {
                return {record.image, record.slot, record.row, record.col};
            }

            /** @brief Orders claims by slot, the one that keeps the slot before its rivals. */
            bool precedes(const Claim& left, const Claim& right) noexcept
            {
                const auto left_place = place_of(left.record);
                const auto right_place = place_of(right.record);
                if (left_place != right_place)
                    return left_place < right_place;
                if (left.fit != right.fit)
                    return left.fit > right.fit;
                return left.record.truth_row < right.record.truth_row;
            }

            /** @brief Replaces @p result by the first claim of every slot, in slot order. */
            void settle_claims(std::vector<Claim>& claims, std::vector<TargetAssignment>& result)
            {
                std::sort(claims.begin(), claims.end(), &precedes);

                result.clear();
                for (const Claim& claim : claims)
                {
                    if (result.empty() || place_of(result.back()) != place_of(claim.record))
                        result.push_back(claim.record);
                }
            }
        } // namespace

        Status validate_shape_ratio_options(const ShapeRatioOptions& options) noexcept
        {
            SA_FAIL_IF(!std::isfinite(options.ratio_limit) || !(options.ratio_limit > 1.0f),
                       StatusCode::InvalidDescription,
                       "'ratio_limit' must be finite and above 1; got {}", options.ratio_limit);
            SA_FAIL_IF(!(options.neighbour_offset >= 0.0f) || !(options.neighbour_offset <= 0.5f),
                       StatusCode::InvalidDescription,
                       "'neighbour_offset' must lie in [0, 0.5]; got {}",
                       options.neighbour_offset);
            return Status();
        }

        ShapeRatioAssignment::ShapeRatioAssignment(const ShapeRatioOptions& options) noexcept
            : options_(options)
        {
            const Status valid = validate_shape_ratio_options(options_);
            SA_FATAL_IF(!valid.is_ok(),
                        "ShapeRatioAssignment was given options that do not validate: {}",
                        std::string(valid.message()));
        }

        Status ShapeRatioAssignment::assign(const AssignmentInput& input,
                                            std::vector<TargetAssignment>& result) const
        {
            SA_FATAL_IF(input.layout == nullptr || input.truth == nullptr,
                        "ShapeRatioAssignment::assign needs a layout and a truth");

            SA_TRY(validate_head_place(input));
            const Detect::GroundTruthBatch& truth = *input.truth;
            SA_TRY(validate_head_truth(truth, input.shape.batch, input.classes, input.network));

            std::vector<Claim> claims;
            for (std::int64_t image = 0; image < truth.batch; ++image)
            {
                for (std::int64_t row = 0; row < truth.max_boxes; ++row)
                {
                    const std::size_t index =
                        static_cast<std::size_t>(image * truth.max_boxes + row);
                    if (truth.valid[index] == 0)
                        continue;

                    TargetAssignment record;
                    record.image = image;
                    record.label = truth.labels[index];
                    record.truth_row = row;
                    claim_slots(input, options_,
                                Detail::read_truth_box(truth.boxes.data() + index * K_BOX_VALUES,
                                                       input.network),
                                record, claims);
                }
            }

            settle_claims(claims, result);
            return Status();
        }

    } // namespace Vision::Detect::Anchor
} // namespace SushiAI
