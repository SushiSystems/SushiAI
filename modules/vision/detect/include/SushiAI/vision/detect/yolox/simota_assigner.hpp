/**************************************************************************/
/* simota_assigner.hpp                                                    */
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
 * @file simota_assigner.hpp
 * @brief Declares SimOTAAssigner, which gives ground-truth boxes to YOLOX's cells on the host.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/assignment.hpp>
#include <SushiAI/vision/detect/yolox/simota_config.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        /** @brief Views the predictions, the cells and the truth of one assigner call. */
        struct SimOTAInputs
        {
            std::int64_t batch = 0;     /**< Images, B. */
            std::int64_t anchors = 0;   /**< Cells over all levels, A. */
            std::int64_t classes = 0;   /**< Classes, C. */
            std::int64_t max_boxes = 0; /**< Ground-truth rows per image, M; may be 0. */

            SushiRuntime::span<const float> scores;  /**< `[B, A, C]` objectness times class. */
            SushiRuntime::span<const float> boxes;   /**< `[B, A, 4]` centre, width, height, px. */
            SushiRuntime::span<const float> centres; /**< `[A, 2]` cell centres, pixels. */
            SushiRuntime::span<const float> strides; /**< `[A]` input pixels per cell. */
            SushiRuntime::span<const std::int64_t> gt_labels; /**< `[B, M]` class indices. */
            SushiRuntime::span<const float> gt_boxes;  /**< `[B, M, 4]` pixel x1 y1 x2 y2. */
            SushiRuntime::span<const std::uint8_t> gt_valid; /**< `[B, M]`; 0 in a padding row. */
        };

        /**
         * @brief Assigns ground-truth boxes to cells by SimOTA (Ge et al., 2021): the cells
         *        inside a box or near its centre are candidates, a truth takes as many of the
         *        cheapest as its best IoUs sum to, and a contested cell goes to the cheapest
         *        truth. A cell inside the box and near the centre comes before every other.
         * @see modules/vision/detect/README.md
         */
        class SimOTAAssigner final
        {
            public:
                /**
                 * @brief Builds an assigner over @p config.
                 * @return The assigner, or InvalidDescription for a radius not above 0, a
                 *         candidate count below 1 or a negative IoU weight.
                 */
                [[nodiscard]] static Result<SimOTAAssigner> make(
                    const SimOTAConfig& config) noexcept;

                /**
                 * @brief Writes the targets of every cell of @p inputs into @p assignment; the
                 *        class target of a matched cell is its box's IoU, at its class.
                 * @return InvalidDescription for extents that are not positive, arrays that do
                 *         not match them, or a label outside the classes.
                 * @pre No score, predicted box or valid ground-truth box value is NaN or infinite.
                 */
                [[nodiscard]] Status assign(const SimOTAInputs& inputs,
                                            Assignment& assignment) noexcept;

            private:
                /** @brief Stores @p config, which make() has checked. */
                explicit SimOTAAssigner(const SimOTAConfig& config) noexcept;

                /** @brief Lists the valid truths of @p image and the candidate cells of them. */
                void find_candidates(const SimOTAInputs& inputs, std::size_t image);

                /** @brief Fills the IoU and the cost of every candidate against every truth. */
                void price_candidates(const SimOTAInputs& inputs, std::size_t image);

                /** @brief Returns how many candidates the truth at @p truth of truths_ takes. */
                [[nodiscard]] std::size_t count_matches(std::size_t truth);

                /** @brief Tells whether pair @p left comes before pair @p right: central first. */
                [[nodiscard]] bool is_cheaper(std::size_t left, std::size_t right) const noexcept;

                /** @brief Gives each truth its cheapest candidates and each candidate one truth. */
                void match_cheapest();

                /** @brief Writes one image's targets from the matches. */
                void write_targets(const SimOTAInputs& inputs, std::size_t image,
                                   Assignment& assignment) const;

                /// @brief Holds the settings of this assigner.
                SimOTAConfig config_;

                /// @brief Holds the valid truth rows of one image, G of them.
                std::vector<std::int64_t> truths_;

                /// @brief Holds the candidate cells of one image, K of them, in anchor order.
                std::vector<std::int64_t> candidates_;

                /// @brief Holds `[K, G]`; 1 where a cell lies inside the box and near its centre.
                std::vector<std::uint8_t> central_;

                /// @brief Holds `[K, G]` IoUs of predicted and truth boxes.
                std::vector<float> ious_;

                /// @brief Holds `[K, G]` costs.
                std::vector<double> costs_;

                /// @brief Holds the index in truths_ of each candidate's truth, `[K]`.
                std::vector<std::size_t> owners_;

                /// @brief Holds one truth's IoUs while the best are summed.
                std::vector<float> ranked_;

                /// @brief Holds the candidate order by one truth's cost.
                std::vector<std::size_t> order_;
        };

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
