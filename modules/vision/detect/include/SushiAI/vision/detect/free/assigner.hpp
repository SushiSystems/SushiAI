/**************************************************************************/
/* assigner.hpp                                                           */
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
 * @file assigner.hpp
 * @brief Declares TaskAlignedAssigner, which gives ground-truth boxes to anchors on the host.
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
#include <SushiAI/vision/detect/free/assigner_config.hpp>
#include <SushiAI/vision/detect/assignment.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        /**
         * @brief Holds the predictions and the ground truth of one assigner call.
         * @see modules/vision/detect/README.md
         */
        struct AssignerInputs
        {
            std::int64_t batch = 0;     /**< Images, B. */
            std::int64_t anchors = 0;   /**< Anchors over all levels, A. */
            std::int64_t max_boxes = 0; /**< Ground-truth rows per image, M; may be 0. */

            SushiRuntime::span<const float> scores;           /**< `[B, A, C]` probabilities. */
            SushiRuntime::span<const float> boxes;            /**< `[B, A, 4]` pixel x1 y1 x2 y2. */
            SushiRuntime::span<const float> anchor_points;    /**< `[A, 2]` x then y, pixels. */
            SushiRuntime::span<const std::int64_t> gt_labels; /**< `[B, M]` class indices. */
            SushiRuntime::span<const float> gt_boxes;         /**< `[B, M, 4]` pixel x1 y1 x2 y2. */
            SushiRuntime::span<const std::uint8_t> gt_valid;  /**< `[B, M]`; 0 in a padding row. */
        };

        /**
         * @brief Assigns ground-truth boxes to anchors by the task-aligned metric.
         * @see modules/vision/detect/README.md
         */
        class TaskAlignedAssigner final
        {
            public:
                /**
                 * @brief Builds an assigner over @p config.
                 * @return The assigner, or InvalidDescription for a topk, a topk2 or a class count
                 *         below 1, or a stride_val or an eps below 0.
                 */
                [[nodiscard]] static Result<TaskAlignedAssigner> make(
                    const AssignerConfig& config) noexcept;

                /**
                 * @brief Writes the targets of every anchor of @p inputs into @p assignment.
                 * @return InvalidDescription for extents that are not positive, arrays that do not
                 *         match them, fewer anchors than topk or topk2, or a label outside the
                 *         classes.
                 * @pre No score, predicted box or valid ground-truth box value is NaN or infinite;
                 *      FreeAssignmentStage refuses them before it calls this.
                 */
                [[nodiscard]] Status assign(const AssignerInputs& inputs,
                                            Assignment& assignment) noexcept;

                /** @brief Returns the settings this assigner was built with. */
                [[nodiscard]] const AssignerConfig& config() const noexcept
                {
                    return config_;
                }

            private:
                /** @brief Holds the rows of one image of an assigner call. */
                struct ImageView;

                /** @brief Stores @p config, which make() has checked. */
                explicit TaskAlignedAssigner(const AssignerConfig& config) noexcept;

                /** @brief Returns InvalidDescription for inputs assign() cannot read. */
                [[nodiscard]] Status check_inputs(const AssignerInputs& inputs) const noexcept;

                /** @brief Gives each valid box the anchors inside it and measures the pairs. */
                void measure_image(const ImageView& image);

                /** @brief Leaves each valid box its held anchors of the @p count best metrics. */
                void keep_best(const ImageView& image, std::int64_t count);

                /** @brief Gives an anchor several boxes hold to the one it overlaps most. */
                void settle_contests(const ImageView& image);

                /** @brief Writes one image's rows of @p assignment from what the boxes hold. */
                void write_targets(const ImageView& image, Assignment& assignment) const;

                /** @brief Writes the label, the index and the box of @p box to the anchor's row. */
                static void write_owner(const ImageView& image, std::size_t box,
                                        std::size_t anchor, Assignment& assignment) noexcept;

                /// @brief Holds the settings of this assigner.
                AssignerConfig config_;

                /// @brief Holds the metric of one image's pairs, `[M, A]`; 0 off a candidate.
                std::vector<float> metrics_;

                /// @brief Holds the overlap of one image's pairs, `[M, A]`; 0 off a candidate.
                std::vector<float> overlaps_;

                /// @brief Holds whether a box holds an anchor of one image, `[M, A]`.
                std::vector<std::uint8_t> holds_;

                /// @brief Holds how many boxes hold each anchor of one image, `[A]`.
                std::vector<std::int32_t> holders_;

                /// @brief Holds the metrics one selection ranks, `[A]`.
                std::vector<float> ranked_;

                /// @brief Holds the anchors one selection returns.
                std::vector<std::int64_t> best_;

                /// @brief Holds the anchors one box keeps after a selection, `[A]`.
                std::vector<std::uint8_t> kept_;
        };

    } // namespace Vision::Detect::Free
} // namespace SushiAI
