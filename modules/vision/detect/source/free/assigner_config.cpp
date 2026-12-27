/**************************************************************************/
/* assigner_config.cpp                                                    */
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
 * @file assigner_config.cpp
 * @brief Implements the assigner settings of the two branches of a detector.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/assigner_config.md
 */

#include <SushiAI/vision/detect/free/assigner_config.hpp>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        namespace
        {
            /** @brief Holds the anchors a box trains in the one-to-many branch. */
            constexpr std::int64_t K_ONE_TO_MANY_ANCHORS = 10;

            /** @brief Holds the anchors a box considers in the one-to-one branch. */
            constexpr std::int64_t K_ONE_TO_ONE_CANDIDATES = 7;

            /** @brief Holds the class-score exponent of both branches. */
            constexpr float K_BRANCH_ALPHA = 0.5f;

            /** @brief Returns the settings both branches share, with the two selection counts. */
            [[nodiscard]] AssignerConfig branch_config(std::int64_t num_classes,
                                                       SushiRuntime::span<const float> strides,
                                                       std::int64_t candidates,
                                                       std::int64_t kept) noexcept
            {
                SA_FATAL_IF(num_classes < 1, "an assigner takes a positive class count; got {}",
                            num_classes);

                AssignerConfig config;
                config.topk = candidates;
                config.topk2 = kept;
                config.num_classes = num_classes;
                config.alpha = K_BRANCH_ALPHA;
                if (!strides.empty())
                    config.stride_val = strides[strides.size() > 1 ? 1 : 0];
                return config;
            }
        } // namespace

        AssignerConfig one_to_many_assigner_config(std::int64_t num_classes,
                                                   SushiRuntime::span<const float> strides) noexcept
        {
            return branch_config(num_classes, strides, K_ONE_TO_MANY_ANCHORS,
                                 K_ONE_TO_MANY_ANCHORS);
        }

        AssignerConfig one_to_one_assigner_config(std::int64_t num_classes,
                                                  SushiRuntime::span<const float> strides) noexcept
        {
            return branch_config(num_classes, strides, K_ONE_TO_ONE_CANDIDATES, 1);
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
