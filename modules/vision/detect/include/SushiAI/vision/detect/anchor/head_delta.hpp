/**************************************************************************/
/* head_delta.hpp                                                         */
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
 * @file head_delta.hpp
 * @brief Declares the training delta of an anchor head and the assignment it records.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/anchor/anchor_layout.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/detect/anchor/head_training_options.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Anchor
    {
        /** @brief Holds the delta of one head and the truths its slots were assigned. */
        struct HeadDelta
        {
            std::vector<float> delta; /**< `[B, H, W, A * (5 + C)]`; training descends -delta. */
            /// @brief Holds `[B, H, W, A]`: the truth row a slot's best anchor took, else -1.
            std::vector<std::int64_t> assigned_row;
            /// @brief Holds `[B, H, W, A]`: the class of that truth, else -1.
            std::vector<std::int64_t> assigned_class;
            std::int64_t assignments = 0; /**< Slots a truth was assigned to, repeats counted. */
            double iou_sum = 0.0;         /**< Sum over assignments of the slot's IoU with it. */
        };

        /**
         * @brief Checks that the box loss of @p training has a delta under a head's coding.
         * @return Success, or InvalidDescription naming the loss and the coding.
         */
        [[nodiscard]] Status check_box_delta(const HeadOptions& options,
                                             const HeadTrainingOptions& training) noexcept;

        /**
         * @brief Computes the delta of a head's `[B, H, W, A * (5 + C)]` output against truths.
         * @param network Size the truth's pixel corners are divided by; both sides positive.
         * @param result Receives the delta and the assignment; a failure leaves it untouched.
         * @return Success, or the failure of validate_head_truth on @p truth.
         * @pre validate_head, validate_head_training and check_box_delta succeed; @p head holds
         *      its shape. Breaking one of these is fatal.
         */
        [[nodiscard]] Status compute_head_delta(
            SushiRuntime::span<const float> head, const HeadShape& shape,
            const HeadOptions& options, const AnchorLayout& layout, std::int64_t head_index,
            const HeadTrainingOptions& training, const Detect::GroundTruthBatch& truth,
            NetworkSize network, HeadDelta& result) noexcept;

        /**
         * @brief Scales every value of each image's part of @p delta by that image's weight.
         * @pre @p weights is empty, which scales nothing, or holds one weight per image.
         */
        void weigh_head_delta(HeadDelta& delta,
                              SushiRuntime::span<const float> weights) noexcept;

    } // namespace Vision::Detect::Anchor
} // namespace SushiAI
